import os
import re
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from transformers import BertTokenizer, TFBertForSequenceClassification
from nltk.stem import PorterStemmer
from langdetect import detect
from deep_translator import GoogleTranslator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import spacy   # 🔹 Added for NLP highlighting

app = Flask(__name__)

# ---------------------------
# Preprocessing
# ---------------------------
stemmer = PorterStemmer()
nlp = spacy.load("en_core_web_sm")  # 🔹 Load spaCy model once

def preprocess_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = [stemmer.stem(word) for word in text.split()]
    return ' '.join(text)

# 🔹 Function to highlight text
def highlight_text(text):
    doc = nlp(text)
    color_map = {
        "NOUN": "red",
        "PROPN": "blue",
        "VERB": "green",
        "ADJ": "black",
        "ADV": "purple",
        "NUM": "brown",
        "DET": "gray"
    }

    highlighted = ""
    for token in doc:
        color = color_map.get(token.pos_, "white")
        highlighted += f"<span style='color:{color}; font-weight:bold'>{token.text}</span> "
    return highlighted

# ---------------------------
# Load Model and Tokenizer
# ---------------------------
MODEL_PATH = 'bertv3_model'
model = TFBertForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# ---------------------------
# Prediction Function
# ---------------------------
def predict_proba(texts):
    inputs = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=42,
        return_tensors='tf'
    )
    preds = model(inputs)
    probs = tf.nn.softmax(preds.logits, axis=-1).numpy()
    return probs

# ---------------------------
# Routes
# ---------------------------
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict_page():
    if request.method == 'POST':
        input_text = request.form['news_text']

        if not input_text.strip():
            return render_template('predict.html', error="Please enter a news headline!")

        # Step 1: Language detection and translation
        try:
            detected_lang = detect(input_text)
            if detected_lang != 'en':
                translated = GoogleTranslator(source='auto', target='en').translate(input_text)
                translation_info = f"Detected Language: {detected_lang.upper()} (Translated to English)"
            else:
                translated = input_text
                translation_info = "Input is already in English"
        except Exception as e:
            translated = input_text
            translation_info = f"Translation failed: {str(e)}"

        # Step 2: Preprocess
        preprocessed_text = preprocess_text(translated)

        # Step 3: Predict
        probs = predict_proba([preprocessed_text])[0]
        predicted_label = np.argmax(probs)

        # Step 4: Plot Probability Graph
        labels = ['Fake', 'Real']
        plt.figure(figsize=(5, 3))
        plt.bar(labels, probs, color=['#E74C3C', '#2ECC71'])
        plt.title('Prediction Probability')
        plt.ylabel('Confidence')
        plt.tight_layout()
        graph_path = os.path.join('static', 'prob_plot.png')
        plt.savefig(graph_path)
        plt.close()

        # 🔹 Step 5: NLP Highlighting
        highlighted_text = highlight_text(translated)

        # Step 6: Render Result Page
        return render_template(
            'result.html',
            text=input_text,
            translated_text=translated,
            translation_info=translation_info,
            prediction="Fake News" if predicted_label == 0 else "Real News",
            image_path=graph_path,
            highlighted_text=highlighted_text  # 🔹 Pass to HTML
        )

    return render_template('predict.html')

@app.route('/about')
def about():
    return render_template('about.html')

# ---------------------------
# Run
# ---------------------------
if __name__ == '__main__':
    app.run(debug=True)
