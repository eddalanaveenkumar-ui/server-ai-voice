import os
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from gradio_client import Client
import shutil
import uuid

app = Flask(__name__)
CORS(app) # Allow CORS for the web UI

# Cache the client connection
try:
    print("Connecting to kenpath/svara-tts...")
    client = Client("kenpath/svara-tts")
    print("Connected successfully.")
except Exception as e:
    print(f"Failed to connect to gradio endpoint: {e}")
    client = None

# A mapping from standard simple language names to what the Svara-TTS API expects
LANGUAGE_MAP = {
    "Assamese": "Assamese (অসমীয়া)",
    "Bengali": "Bengali (বাংলা)",
    "Bhojpuri": "Bhojpuri (भोजपुरी)",
    "Bodo": "Bodo (बर’/बड़ो)",
    "Chhattisgarhi": "Chhattisgarhi (छत्तीसगढ़ी)",
    "Dogri": "Dogri (डोगरी)",
    "English": "English (Indian)",
    "Hinglish": "Hindi (हिन्दी)", # Map Hinglish to Hindi
    "Gujarati": "Gujarati (ગુજરાતી)",
    "Hindi": "Hindi (हिन्दी)",
    "Kannada": "Kannada (ಕನ್ನಡ)",
    "Maithili": "Maithili (मैथिली)",
    "Magahi": "Magahi (मगही)",
    "Malayalam": "Malayalam (മലയാളം)",
    "Marathi": "Marathi (मराठी)",
    "Nepali": "Nepali (नेपाली)",
    "Punjabi": "Punjabi (ਪੰਜਾਬੀ)",
    "Urdu": "Hindi (हिन्दी)", # Urdu is highly mutually intelligible with Hindi in spoken form, Svara doesn't have Urdu explicitly
    "Sanskrit": "Sanskrit (संस्कृतम्)",
    "Tamil": "Tamil (தமிழ்)",
    "Telugu": "Telugu (తెలుగు)"
}

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

@app.route('/api/tts', methods=['POST'])
def tts():
    if not client:
        return jsonify({"error": "Gradio client not initialized"}), 500

    data = request.json
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' in request"}), 400

    text = data['text']
    lang = data.get('language', 'English')
    gender = data.get('gender', 'Female') # Male or Female

    # Map language
    mapped_lang = LANGUAGE_MAP.get(lang, "English (Indian)")

    try:
        # Call the Svara TTS space via Gradio
        # Returns: str (filepath)
        result = client.predict(
                language=mapped_lang,
                gender=gender,
                text=text,
                temperature=0.7,
                top_p=0.8,
                repetition_penalty=1.1,
                max_new_tokens=2048,
                api_name="/generate_speech"
        )
        
        # Result might be a tuple returning multiple outputs based on original interface,
        # but the JSON schema showed exactly 1 return of type filepath (Audio)
        audio_path = result if isinstance(result, str) else result[0]
        
        if not os.path.exists(audio_path):
            return jsonify({"error": "Failed to generate audio file"}), 500

        # Return the generated file
        return send_file(audio_path, mimetype="audio/wav")

    except Exception as e:
        print(f"Error generating TTS: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.msup', port=port)
