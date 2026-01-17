from flask import Flask, request, jsonify
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
import numpy as np
import pickle
from joblib import load
from flask_cors import CORS
import json
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, AutoModelForSequenceClassification, AutoTokenizer
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

@app.route('/users', methods=['GET'])
def get_users():
    try:
        file_path = 'C:\clg\Mainproject\india_cyberbullying.json'
        print(f"Loading file from: {file_path}")
        with open(file_path, 'r') as file:
            user_data = json.load(file)
        print("File loaded successfully.")

        if not isinstance(user_data, list):
            raise ValueError("JSON data is not a list.")

        start = int(request.args.get('start', 0))
        limit = int(request.args.get('limit', 2000))
        print(f"Pagination parameters - Start: {start}, Limit: {limit}")

        paginated_data = user_data[start:start + limit]
        print(f"Returning {len(paginated_data)} records.")
        return jsonify(paginated_data)
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {e}")
        return jsonify({"error": "Invalid JSON format in the file."}), 500
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/cyberbullying_users', methods=['GET'])
def get_cyberbullying_users():
    try:
        file_path = 'C:\\clg\\Mainproject\\cyberbullying_data.json'
        print(f"Loading file from: {file_path}")
        
        with open(file_path, 'r') as file:
            user_data = json.load(file)
        
        if not isinstance(user_data, list):
            raise ValueError("JSON data is not a list.")

        # Pagination parameters
        start = int(request.args.get('start', 0))
        limit = int(request.args.get('limit', 2000))
        print(f"Pagination parameters - Start: {start}, Limit: {limit}")

        paginated_data = user_data[start:start + limit]
        print(f"Returning {len(paginated_data)} records.")
        return jsonify(paginated_data)
    except FileNotFoundError:
        print("Cyberbullying data file not found.")
        return jsonify({"error": "Cyberbullying data file not found."}), 404
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {e}")
        return jsonify({"error": "Invalid JSON format in the file."}), 500
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/move_user', methods=['POST'])
def move_user():
    try:
        user = request.json
        if not user:
            return jsonify({"error": "No user data provided."}), 400

        source_file = 'C:\\clg\\Mainproject\\india_cyberbullying.json'
        target_file = 'C:\\clg\\Mainproject\\casefile_counseling.json'

        # Load source data
        with open(source_file, 'r') as file:
            source_data = json.load(file)

        # Remove the user from the source data
        source_data = [u for u in source_data if u.get('user_id') != user.get('user_id')]

        # Save updated source data
        with open(source_file, 'w') as file:
            json.dump(source_data, file, indent=4)

        # Load target data
        try:
            with open(target_file, 'r') as file:
                target_data = json.load(file)
        except FileNotFoundError:
            target_data = []

        # Add the user to the target data
        target_data.append(user)

        # Save updated target data
        with open(target_file, 'w') as file:
            json.dump(target_data, file, indent=4)

        return jsonify({"success": True, "message": "User moved successfully."})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict_category_and_similar_incidents():
    try:
        # Updated paths to the required files
        distilbert_model_path = r"C:\clg\Mainproject\distilbert_trained_model"
        label_encoder_path = r"C:\clg\Mainproject\saved_models\label_encoder.pkl"
        metadata_path = r"C:\clg\Mainproject\Sbert_trained_model\metadata.csv"
        sbert_embeddings_path = r"C:\clg\Mainproject\Sbert_trained_model\sbert_embeddings.pt"

        # Debugging: Print file paths
        print(f"Loading DistilBERT model from: {distilbert_model_path}")
        print(f"Loading label encoder from: {label_encoder_path}")
        print(f"Loading metadata from: {metadata_path}")
        print(f"Loading SBERT embeddings from: {sbert_embeddings_path}")

        # Load DistilBERT model and tokenizer
        distilbert_model = AutoModelForSequenceClassification.from_pretrained(distilbert_model_path)
        tokenizer = AutoTokenizer.from_pretrained(distilbert_model_path)

        # Load label encoder
        with open(label_encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)

        # Load metadata and saved embeddings
        metadata = pd.read_csv(metadata_path)
        saved_embeddings = torch.load(sbert_embeddings_path, map_location=torch.device('cpu'))

        # Load SBERT model
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Get the input text from the request
        input_data = request.json
        if not input_data or 'text' not in input_data:
            return jsonify({"error": "No text provided for prediction."}), 400

        input_text = input_data['text']

        # Initialize variables for the response
        predicted_category = None
        similar_incidents = []

        # Perform bullying prediction
        try:
            inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
            outputs = distilbert_model(**inputs)
            logits = outputs.logits
            predicted_class = torch.argmax(logits, dim=1).item()
            predicted_category = label_encoder.inverse_transform([predicted_class])[0]
            print(f"Predicted category: {predicted_category}")
        except Exception as e:
            print(f"Error during bullying prediction: {e}")

        # Find similar incidents using SBERT embeddings
        try:
            input_embedding = sbert_model.encode(input_text, convert_to_tensor=True)

            # Compute cosine similarity
            similarities = cosine_similarity(input_embedding.unsqueeze(0).numpy(), saved_embeddings.numpy())
            top_indices = similarities.argsort()[0][-5:][::-1]  # Get top 5 similar incidents

            # Retrieve metadata for similar incidents
            similar_incidents = metadata.iloc[top_indices].to_dict(orient='records')
            print(f"Found {len(similar_incidents)} similar incidents.")
        except Exception as e:
            print(f"Error finding similar incidents: {e}")

        # If no category is predicted, use the category of the top similar incident
        if not predicted_category and similar_incidents:
            predicted_category = similar_incidents[0].get('label', 'Unknown')

        # Return the predicted category and similar incidents
        return jsonify({
            "bullying_label": predicted_category,
            "similar_incidents": similar_incidents
        })
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/analytics', methods=['GET'])
def get_analytics():
    try:
        # Load the CSV file
        file_path = r"C:\clg\Mainproject\encoded_data.csv"
        df = pd.read_csv(file_path)

        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

        # Add text length column
        df['text_length'] = df['text'].apply(lambda x: len(str(x)))

        # Extract email domain
        df['email_domain'] = df['email'].apply(lambda x: str(x).split('@')[-1] if pd.notnull(x) else None)

        # Prepare analytics data
        analytics = {
            "summary": df.describe(include='all').to_dict(),
            "top_platforms": df['platform'].value_counts().head(10).to_dict(),
            "top_categories": df['category'].value_counts().head(10).to_dict(),
            "top_locations": df['location'].value_counts().head(10).to_dict(),
            "top_email_domains": df['email_domain'].value_counts().head(10).to_dict(),
            "text_length_stats": {
                "mean": round(df['text_length'].mean(), 2),
                "median": round(df['text_length'].median(), 2),
                "min": df['text_length'].min(),
                "max": df['text_length'].max()
            },
            "monthly_record_counts": df['timestamp'].dt.to_period('M').value_counts().sort_index().to_dict(),
            "label_distribution": df['label'].value_counts().to_dict(),
            "missing_values": df.isnull().sum().to_dict()
        }

        print("Analytics Data:", analytics)  # Debug print
        return jsonify(analytics)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5010)