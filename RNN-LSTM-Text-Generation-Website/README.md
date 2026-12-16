# RNN-LSTM Next-Word Prediction and Sentence Generation Website

A Flask web application that serves your trained Simple RNN and LSTM models for next-word prediction and iterative sentence generation.

## Features
- Select the LSTM or Simple RNN model.
- Predict one next word from a starting phrase.
- Generate a user-selected number of words.
- Copy the generated text.
- Responsive, clean white interface.

## Project structure
```text
RNN-LSTM-Text-Generation-Website/
├── app.py
├── requirements.txt
├── models/
│   ├── lstm_model_general.h5
│   ├── rnn_model_general.h5
│   ├── tokenizer.pickle.pkl
│   └── max_len.pickle.pkl
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## Setup
Use Python 3.10 or 3.11 for compatibility with TensorFlow 2.15.

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the website:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5000` in your browser.

## How it works
The Flask backend loads the saved tokenizer, maximum sequence length, and selected Keras model. It converts the input phrase to token IDs, pads it to the model's expected input length, and predicts the next token. Sentence generation repeats this prediction process, appending each predicted word to the input sequence.

## Important
- Keep the tokenizer and maximum sequence length from the same training run as the model.
- The included model files were trained with a 31-token input sequence and a 1,000-unit output layer (as read from the uploaded HDF5 model configurations).
- This website uses greedy decoding (the highest-probability word each step). Repetitive output can occur, especially with a small or repetitive training corpus.
- Pickle files should only be loaded if you trust their source.
- This is a local development Flask server, not a production deployment configuration.

## Author
**Ritesh Lakhlan**

Created as a Deep Learning and Natural Language Processing project.
