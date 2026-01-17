from flask import Flask, request, jsonify
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from sentence_transformers import SentenceTransformer

app = Flask(__name__)

# Unified route for bullying detection and finding similar incidents
@app.route('/analyze_incident', methods=['POST'])
def analyze_incident():
    try:
        # Paths to the required files
        distilbert_model_path = "C:/clg/Mainproject/distilbert_trained_model"
        label_encoder_path = "C:\\clg\\Mainproject\\label_encoder.pkl"
        metadata_path = "C:/clg/Mainproject/saved_embeddings_metadata/metadata.csv"
        sbert_embeddings_path = "C:/clg/Mainproject/saved_embeddings_metadata/sbert_embeddings.pt"

        # Load DistilBERT model and tokenizer
        distilbert_model = AutoModelForSequenceClassification.from_pretrained(distilbert_model_path)
        tokenizer = AutoTokenizer.from_pretrained(distilbert_model_path)

        # Load label encoder
        with open(label_encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)

        # Load metadata and saved embeddings
        metadata = pd.read_csv(metadata_path)
        saved_embeddings = torch.load(sbert_embeddings_path)

        # Load SBERT model
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Parse the input data
        data = request.json
        text = data.get('text', '')
        incident_text = data.get('incident_text', '')

        response = {}

        # Perform bullying prediction if 'text' is provided
        if text:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
            outputs = distilbert_model(**inputs)
            logits = outputs.logits
            predicted_class = torch.argmax(logits, dim=1).item()
            label = label_encoder.inverse_transform([predicted_class])[0]
            response['bullying_label'] = label

        # Perform similarity search if 'incident_text' is provided
        if incident_text:
            new_embedding = sbert_model.encode(incident_text).reshape(1, -1)

            # Compute cosine similarity with saved embeddings
            similarities = cosine_similarity(new_embedding, saved_embeddings)
            top_indices = similarities[0].argsort()[-5:][::-1]  # Top 5 similar indices

            # Retrieve metadata for the top 5 similar incidents
            top_metadata = metadata.iloc[top_indices]
            top_scores = similarities[0][top_indices]

            similar_incidents = []
            for i, (meta, score) in enumerate(zip(top_metadata.iterrows(), top_scores)):
                incident_description = meta[1].get('incident_description', '[Description not available]')
                similar_incidents.append({
                    'rank': i + 1,
                    'incident_description': incident_description,
                    'similarity_score': score
                })
            response['similar_incidents'] = similar_incidents

        if not response:
            return jsonify({'error': 'At least one of "text" or "incident_text" fields is required.'}), 400

        return jsonify(response)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Main execution
if __name__ == "__main__":
    app.run(debug=True)