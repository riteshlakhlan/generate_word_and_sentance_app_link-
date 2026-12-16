import os
import pickle
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)

# The saved max_len is 31, and the uploaded model input shape is (None, 31).

class KerasCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "keras.src.legacy.preprocessing.text":
            from tensorflow.keras.preprocessing.text import Tokenizer
            if name == "Tokenizer":
                return Tokenizer

        return super().find_class(module, name)


with open(MODEL_DIR / "tokenizer.pickle.pkl", "rb") as file:
    tokenizer = KerasCompatUnpickler(file).load()


with open(MODEL_DIR / "max_len.pickle.pkl", "rb") as file:
    MAX_LEN = int(pickle.load(file))

MODEL_PATHS = {
    "lstm": MODEL_DIR / "lstm_model_general.h5",
    "rnn": MODEL_DIR / "rnn_model_general.h5",
}
models = {}
# Compatibility fix for older saved Keras models
from tensorflow.keras.layers import Embedding

_original_embedding_init = Embedding.__init__

def _compatible_embedding_init(self, *args, **kwargs):
    if kwargs.get("quantization_config") is None:
        kwargs.pop("quantization_config", None)
    _original_embedding_init(self, *args, **kwargs)

Embedding.__init__ = _compatible_embedding_init
from tensorflow.keras.initializers import GlorotUniform

_original_glorot_init = GlorotUniform.__init__

def _compatible_glorot_init(self, *args, **kwargs):
    kwargs.pop("input_axes", None)
    kwargs.pop("output_axes", None)
    _original_glorot_init(self, *args, **kwargs)

GlorotUniform.__init__ = _compatible_glorot_init

from keras.src.layers.layer import Layer

_original_layer_init = Layer.__init__

def _compatible_layer_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    _original_layer_init(self, *args, **kwargs)

Layer.__init__ = _compatible_layer_init
def get_model(model_name):
    """Load a model only when it is first requested."""
    if model_name not in MODEL_PATHS:
        raise ValueError("Choose either RNN or LSTM.")
    if model_name not in models:
        path = MODEL_PATHS[model_name]
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path.name}")
        models[model_name] = load_model(path, compile=False)
    return models[model_name]

def predict_next_word(text, model_name):
    sequence = tokenizer.texts_to_sequences([text])[0]
    if not sequence:
        raise ValueError(
            "I could not recognize any words from your input. "
            "Try words that appear in the training vocabulary."
        )

    # Keep the most recent tokens and pad to the model's required input length.
    sequence = sequence[-MAX_LEN:]
    padded = pad_sequences([sequence], maxlen=MAX_LEN, padding="pre")
    model = get_model(model_name)
    probabilities = model.predict(padded, verbose=0)[0]

    # Select the most likely token. Index 0 is padding, not a word.
    ranked_indices = np.argsort(probabilities)[::-1]
    for index in ranked_indices:
        index = int(index)
        word = tokenizer.index_word.get(index)
        if index != 0 and word:
            return word
    raise ValueError("The model did not return a usable next word.")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    model_name = str(data.get("model", "lstm")).lower()
    mode = str(data.get("mode", "next")).lower()

    try:
        requested_words = int(data.get("num_words", 15))
    except (TypeError, ValueError):
        return jsonify(error="Word count must be a whole number."), 400

    if not prompt:
        return jsonify(error="Please enter a starting phrase."), 400
    if mode not in {"next", "sentence"}:
        return jsonify(error="Choose next-word prediction or sentence generation."), 400
    if not 1 <= requested_words <= 100:
        return jsonify(error="Choose a word count between 1 and 100."), 400

    try:
        if mode == "next":
            word = predict_next_word(prompt, model_name)
            return jsonify(
                result=word,
                full_text=f"{prompt} {word}",
                model=model_name.upper(),
                mode="Next-word prediction",
            )

        generated = []
        current_text = prompt
        for _ in range(requested_words):
            next_word = predict_next_word(current_text, model_name)
            generated.append(next_word)
            current_text = f"{current_text} {next_word}"

        return jsonify(
            result=" ".join(generated),
            full_text=current_text,
            model=model_name.upper(),
            mode="Sentence generation",
            generated_count=len(generated),
        )

    except (ValueError, FileNotFoundError) as error:
        return jsonify(error=str(error)), 400
    except Exception as error:
        app.logger.exception("Text generation failed")
        return jsonify(error=f"Generation failed: {error}"), 500

if __name__ == "__main__":
    # For local development. For deployment, use a production WSGI server.
    app.run(host="127.0.0.1", port=5000, debug=False)
