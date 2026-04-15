import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from tkinter import filedialog
import pandas as pd
import pickle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import smtplib
from email.mime.text import MIMEText
import time
from ReviewDatasetLoad import df
from Preprocess import preprocess_review
# In GUI first we will load saved files, take the review, preprocess it and predict the sentiment and show the result in the GUI
# Load the trained model and vectorizer
with open('sentiment_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('vectorizer.pkl', 'rb') as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

# Calculate sentiment counts for display in the GUI
sentiment_counts = df["sentiment"].value_counts()

#set current_index to 0 to show from the first review in the dataset(it will start from the 0th index of the dataframe)
current_index = [0]

#create a GUI window using tkinter library
root = tk.Tk()
root.title("Sentiment Analysis of Customer Reviews")
# Set the window size
root.geometry("1100x700")

#imported emoji library from PIL to show the emoji images for the predicted sentiment
happy_emoji = ImageTk.PhotoImage(Image.open("happy_emoji.png").resize((80,80))) # load the happy emoji image and resize it to 80x80
sad_emoji = ImageTk.PhotoImage(Image.open("sad_emoji.png").resize((80,80))) # load the sad emoji image and resize it to 80x80
neutral_emoji = ImageTk.PhotoImage(Image.open("neutral_emoji.png").resize((80,80))) # load the neutral emoji image and resize it to 80x80

# Create a labels to display title lable, emojilable, review lable and sentiment prediction lable
title_label = ttk.Label(root, text="Sentiment Analysis of Customer Reviews", font=("calibri", 16, "bold"))
title_label.pack(pady=10) #pady is used to add some space between the title label and the review label
# sentiment counts label
counts_text = f"""
Sentiment Counts:
Positive: {sentiment_counts.get('positive', 0)}
Neutral: {sentiment_counts.get('neutral', 0)}
Negative: {sentiment_counts.get('negative', 0)}

"""
sentiment_counts_label = ttk.Label(
    root,
    text=counts_text,
    font=("calibri", 12),
    justify="left"
)
sentiment_counts_label.place(x=20, y=60)

# Emoji label
emoji_label = tk.Label(root)
emoji_label.place(x=460, y=80)

#graph label
fig = plt.Figure(figsize=(4, 3))
ax = fig.add_subplot(111)

sentiment_counts.plot(kind='bar', ax=ax, color=['green', 'blue', 'red'])

ax.set_title('Sentiment Distribution')
ax.set_xlabel('Sentiment')
ax.set_ylabel('Count')

#ax.set_title("Sentiment Distribution")
ax.set_xticklabels(sentiment_counts.index, rotation=0)

fig.tight_layout()

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.draw()
canvas.get_tk_widget().place(x=980, y=50, height=380)


#I found some reviews are very long and not properly shown in the GUI window So I am using scrollable on 
# the review lable to show the full review text in the GUI window and better user experience.
# Review label
# Scrollable review label- create ONLY ONCE
text_frame = tk.Frame(root)
#text_frame.pack(pady=120, fill="both", expand=True)
text_frame.place(x=20, y=190, width=960, height=250)

scrollbar = tk.Scrollbar(text_frame)
scrollbar.pack(side="right", fill="y")

review_label = tk.Text(
    text_frame,
    wrap="word",
    yscrollcommand=scrollbar.set,
    font=("calibri", 12),
    height=15
)
review_label.pack(side="left", fill="both", expand=True)

scrollbar.config(command=review_label.yview)
# Sentiment prediction label
sentiment_label = ttk.Label(root, text="", font=("calibri", 16, "bold"))
sentiment_label.place(x=560, y=470) #pady is used to add some space between the sentiment prediction label and the buttons

# to meaasure the scalability & performance of the model and how many reviews are predicted in a minute and how many reviews processed 
# and how much time taken to process the reviews and predict the sentiment for each review in the dataset and show the result in the GUI window.
#creating a label to show the performance metrics of the model in the GUI window.
performance_label = ttk.Label(root, text="", font=("calibri", 12))
performance_label.place(x=500, y=600)

#function to update(prediction) the review and emoji 
def predict_review(index):
    review_text= df['detailed review'].iloc[index]  # get the review text from the dataframe using the index
    processed_review = preprocess_review(review_text) # preprocess the review text using the preprocess_review function
    X_review = vectorizer.transform([processed_review]) # convert the preprocessed review text into numbers using the vectorizer
    predicted_review = model.predict(X_review)[0] # predict the sentiment using the trained model
    
    emoji_mapping = {1: happy_emoji, 0: neutral_emoji, -1: sad_emoji} # mapping of predicted sentiment labels to corresponding emoji images

    if predicted_review == 1: # if the predicted sentiment is positive
        sentiment_text = "Positive"
    elif predicted_review == 0: # if the predicted sentiment is neutral
        sentiment_text = "Neutral"
    else: # if the predicted sentiment is negative
        sentiment_text = "Negative"
    
    #Storing the predicted sentiment in the dataframe using the loc method of pandas. 
    #Here index is the row index and predicted_sentiment is the column name where we want to store the predicted sentiment text.
    df.loc[index, "predicted_sentiment"] = sentiment_text

    emoji_image = emoji_mapping.get(predicted_review, neutral_emoji) # get the corresponding emoji image based on the predicted sentiment label

    emoji_label.config(image=emoji_image)
    emoji_label.image = emoji_image


# review_label.config(text=review_text)
    review_label.delete("1.0", tk.END)
    review_label.insert(tk.END, review_text)
    review_label.yview_moveto(0)   # scroll back to top
    
    sentiment_label.config(text=f"Predicted Sentiment: {sentiment_text}")

def load_new_file():
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])

    if file_path:
        new_df = pd.read_csv(file_path)

        #make sure the new file has the same column name as the original df if not renamre it to match the original df column name
        if "review" in new_df.columns:
           new_df.rename(columns={"review": "detailed review"}, inplace=True)

        new_df["predicted_sentiment"] = new_df["detailed review"].apply(
            lambda x: model.predict(vectorizer.transform([preprocess_review(x)]))[0])

        label_map = {1: "Positive", 0: "Neutral", -1: "Negative"}
        new_df["predicted_sentiment"] = new_df["predicted_sentiment"].map(label_map)

        new_df.to_csv("uploaded_reviews_output.csv", index=False)
        print("New file processed and saved successfully.")

#create email funtion to send the email alert to the user when the negative sentiment reviews are more than 8000
def send_email_alert(negative_count):
    sender_email = "madhavik0999@gmail.com"
    receiver_email = "madhavik0999@gmail.com"
    app_password = "your_app_password"

    subject = "Alert: High Negative Reviews"
    body = f"Warning! Negative reviews are high: {negative_count}"

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = receiver_email

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, app_password)
        server.send_message(msg)
        server.quit()
        print("Email alert sent successfully!")
    except Exception as e:
        print("Error sending email:", e)
# checking the negative sentiment count and sending email alert if the count is more than 8000
def check_negative_email_alert():
    negative_count = sentiment_counts.get("negative", 0)

    if negative_count > 8000:
        send_email_alert(negative_count)

def next_review():
    current_index[0] = (current_index[0] + 1) % len(df)
    predict_review(current_index[0])

def previous_review():
    current_index[0] = (current_index[0] - 1) % len(df)
    predict_review(current_index[0])

#while program is running - dataframe will be updated with the predicted sentiment for each review in memory but want to keep it permanent save it to file(CSV) 
# when user clicks on the "Save Results" button in the GUI.
def save_results():
    df.to_csv("updated_reviews.csv", index=False)
    print("Predicted results saved successfully.")

#creating a fuction to calculate the performance metrics of the model - total time taken to process the reviews and 
# predict the sentiment for each review in the dataset and how many reviews are predicted in a minute and show the result in the GUI window.
def performance_test():
    start_time = time.time()

    processed_results = []

    for review in df["detailed review"]:
        processed_review = preprocess_review(review)
        X_review = vectorizer.transform([processed_review])
        predicted_review = model.predict(X_review)[0]
        processed_results.append(predicted_review)

    end_time = time.time()

    total_reviews = len(df)
    total_time = end_time - start_time
    reviews_per_minute = (total_reviews / total_time) * 60 if total_time > 0 else 0

    result_text = f"Processed {total_reviews} reviews in {total_time:.2f} seconds | Reviews per minute: {reviews_per_minute:.2f}"

    performance_label.config(text=result_text)

    print(f"Total reviews processed: {total_reviews}")
    print(f"Total time taken: {total_time:.2f} seconds")
    print(f"Reviews per minute: {reviews_per_minute:.2f}")

button_frame = tk.Frame(root)
button_frame.place(x=400, y=530)

prev_button = ttk.Button(button_frame, text="Previous Review", command=previous_review)
prev_button.grid(row=0, column=0, padx=10)

next_button = ttk.Button(button_frame, text="Next Review", command=next_review)
next_button.grid(row=0, column=1, padx=10)

save_button = ttk.Button(button_frame, text="Save Results", command=save_results)
save_button.grid(row=0, column=2, padx=10)

upload_button = ttk.Button(button_frame, text="Upload File", command=load_new_file)
upload_button.grid(row=0, column=3, padx=10)

alert_button = ttk.Button(button_frame, text="Send Alert", command=check_negative_email_alert)
alert_button.grid(row=0, column=4, padx=10)

#adding the button to test the performance of the model and show the result in the GUI window.
performance_button = ttk.Button(button_frame, text="Test Performance", command=performance_test)
performance_button.grid(row=0, column=5, padx=10)

predict_review(current_index[0])

#call the negative email alert funtion to check the threshold is crossed or not send the email alert to the user.
check_negative_email_alert()

root.mainloop()
