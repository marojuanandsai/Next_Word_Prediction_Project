
# Next Word Prediction Using LSTM

## Project Overview
An NLP Deep Learning project that predicts the next word in a sentence using Long Short-Term Memory (LSTM).

## Objective
To develop a next-word prediction model that learns word sequence patterns and predicts the most probable next word.

## Dataset
- WikiText-2 Dataset
- Source: Hugging Face / Salesforce
- Training, validation and testing splits

## Technologies Used
- Python
- Pandas and NumPy
- TensorFlow and Keras
- NLP
- LSTM
- Matplotlib
- Streamlit

## Data Preprocessing
1. Text cleaning
2. Removing empty rows
3. Tokenization
4. Numerical sequence conversion
5. Padding sequences

## Model Architecture
- Input Layer
- Embedding Layer
- LSTM Layer
- Dense Layer
- Softmax Activation

## Model Evaluation

| Metric | Score |
|---|---:|
| Test Accuracy | 13.32% |
| Top-5 Accuracy | 25.71% |
| Test Loss | 6.6969 |
| Perplexity | 809.8761 |

## Visualizations
- Training vs Validation Accuracy
- Training vs Validation Loss

## Streamlit Application
An interactive web application where users can enter sentences and receive next-word predictions.

## How to Run

Install dependencies:

pip install -r requirements.txt

Run application:

streamlit run next_word_app.py

## Project Conclusion
This project demonstrates the implementation of an LSTM-based language model for next-word prediction using NLP and Deep Learning.

The current model provides a working prediction prototype, with scope for further accuracy improvement.

## Author
Anand
