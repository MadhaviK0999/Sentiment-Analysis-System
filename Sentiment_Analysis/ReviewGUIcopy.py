import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import pandas as pd
import pickle
from ReviewDatasetLoad import df
from Preprocess import preprocess_review
# In GUI first we will load saved files, take the review, preprocess it and predict the sentiment and show the result in the GUI
# Load the trained model and vectorizer
with open('sentiment_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('vectorizer.pkl', 'rb') as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

#set current_index to 0 to show from the first review in the dataset(it will start from the 0th index of the dataframe)
current_index = [0]

#create a GUI window using tkinter library
root = tk.Tk()
root.title("Sentiment Analysis of Customer Reviews")
# Set the window size
root.geometry("500x400")

#imported emoji library from PIL to show the emoji images for the predicted sentiment
happy_emoji = ImageTk.PhotoImage(Image.open("happy_emoji.png").resize((80,80))) # load the happy emoji image and resize it to 80x80
sad_emoji = ImageTk.PhotoImage(Image.open("sad_emoji.png").resize((80,80))) # load the sad emoji image and resize it to 80x80
neutral_emoji = ImageTk.PhotoImage(Image.open("neutral_emoji.png").resize((80,80))) # load the neutral emoji image and resize it to 80x80

# Create a labels to display title lable, emojilable, review lable and sentiment prediction lable
title_label = ttk.Label(root, text="Sentiment Analysis of Customer Reviews", font=("calibri", 16, "bold"))
title_label.pack(pady=10) #pady is used to add some space between the title label and the review label
# Emoji label
emoji_label = tk.Label(root)
emoji_label.pack(pady=10)
# Review label
review_label = ttk.Label(root, text="", wraplength=600, justify="center", font=("calibri", 12))
review_label.pack(pady=20) #pady is used to add some space between the review label and the sentiment prediction label
# Sentiment prediction label
sentiment_label = ttk.Label(root, text="", font=("calibri", 14, "bold"))
sentiment_label.pack(pady=10) #pady is used to add some space between the sentiment prediction label and the buttons

#function to update(prediction) the review and emoji 
def predict_review(index):
    review_text= df['detailed review'].iloc[index]  # get the review text from the dataframe using the index
    processed_review = preprocess_review(review_text) # preprocess the review text using the preprocess_review function
    X_review = vectorizer.transform([processed_review]) # convert the preprocessed review text into numbers using the vectorizer
    predicted_review = model.predict(X_review)[0] # predict the sentiment using the trained model
    
    emoji_mapping = {1: happy_emoji, 0: sad_emoji, 2: neutral_emoji} # mapping of predicted sentiment labels to corresponding emoji images

    if predicted_review == 1: # if the predicted sentiment is positive
        sentiment_text = "Positive"
    elif predicted_review == 0: # if the predicted sentiment is neutral
        sentiment_text = "Negative"
    else: # if the predicted sentiment is neutral
        sentiment_text = "Neutral"

    emoji_image = emoji_mapping.get(predicted_review, neutral_emoji) # get the corresponding emoji image based on the predicted sentiment label

    emoji_label.config(image=emoji_image)
    emoji_label.image = emoji_image

    review_label.config(text=review_text)
    
    sentiment_label.config(text=f"Predicted Sentiment: {sentiment_text}")

def next_review():
    current_index[0] = (current_index[0] + 1) % len(df['detailed review'])
    predict_review(current_index[0])

def previous_review():
    current_index[0] = (current_index[0] - 1) % len(df['detailed review'])
    predict_review(current_index[0])

button_frame = tk.Frame(root)
button_frame.pack(pady=20)

prev_button = ttk.Button(button_frame, text="Previous Review", command=previous_review)
prev_button.grid(row=0, column=0, padx=10)

next_button = ttk.Button(button_frame, text="Next Review", command=next_review)
next_button.grid(row=0, column=1, padx=10)

predict_review(current_index[0])

root.mainloop()
