# Sentiment Analysis System – Project Explanation
This project focuses on predicting the sentiment of customer reviews as Positive, Neutral, or Negative by building an end-to-end automated system with a graphical user interface.

# 1. Dataset Handling
To begin with, I used a Kaggle IMDB movie reviews dataset containing customer feedback.
- I created a Python file `ReviewDatasetLoad.py` to load the dataset into a Pandas DataFrame.  
- Initially, the dataset contained two columns: review and sentiment.  
- As per the requirement, I renamed the column "review" to "detailed review" for better clarity.  
- Since the dataset contained only positive and negative reviews, I used the TextBlob library to generate a polarity score and assign neutral sentiment where the score falls between -0.03 and 0.03.  
- This approach helped in creating a more balanced dataset compared to random masking.

# 2. Data Preprocessing
Next, I focused on cleaning the data by creating a file `Preprocess.py`.
The preprocessing steps include:
- Removing HTML tags and special characters using regular expressions (`re` module)  
- Converting all text to lowercase  
- Tokenizing sentences into words (using `split()`)  
- Removing stopwords (e.g., *the, is, a*) using NLTK corpus  
- Applying lemmatization using NLTK to convert words into their base form  
Finally, all cleaned words are joined back into a sentence for model training.

# 3. Model Training
After preprocessing, I trained the model using `ReviewTrainModel.py`.
- First, I converted text into numerical format using CountVectorizer, since machine learning models understand only numbers  
- I used n-grams (1 to 3 words) to capture better context in the text  
- I mapped sentiment labels:
  - Positive → 1  
  - Neutral → 0  
  - Negative → -1  
- Then, I trained the model using Multinomial Naive Bayes, which is well suited for text classification  
After training:
- I saved the model as `sentiment_model.pkl`  
- I saved the vectorizer as `vectorizer.pkl` using the pickle library  
These files allow reuse of the trained model without retraining every time.

# 4. GUI Development (Tkinter)
To display the results, I developed a GUI using Tkinter in `ReviewGUI.py`.
The GUI includes:
- Title label and sentiment counts (Positive, Neutral, Negative)  
- Emoji display based on predicted sentiment  
- Scrollable review text for better readability  
- Navigation buttons (Next / Previous) to browse reviews  
When a user clicks a button:
- The review is preprocessed  
- Converted into numbers using the vectorizer  
- Sentiment is predicted using the trained model  
- Results are displayed instantly  

# 5. Additional Features (Automation)
To meet automation requirements, I implemented:
 Save Results
- Predicted sentiments are saved into `updated_reviews.csv`

# Upload New File
- Users can upload a new dataset (CSV)  
- The system automatically processes and predicts sentiments  
- Results are saved in `uploaded_reviews_output.csv`

# Email Alert
- If negative reviews exceed a threshold (e.g., 8000), an email alert is triggered using `smtplib`

# Performance Monitoring
- Calculated:
  - Total processing time  
  - Reviews processed per minute  
- Displayed results in the GUI  

# 6. Data Visualization
- Used Matplotlib to create a bar chart  
- Displayed sentiment distribution:
  - X-axis → Sentiment  
  - Y-axis → Count  
This helps in better analysis and decision-making.

# 7. Final Outcome
When I run `ReviewGUI.py`, the system:
- Loads the trained model  
- Displays reviews and predicted sentiment  
- Shows emoji representation  
- Displays sentiment counts and graph  
- Supports file upload and automation  
- Sends alerts when required  
- Monitors performance  

# GUI – Result Window
The GUI provides an interactive interface where users can view reviews, analyze sentiment, and visualize results in real time.
- GUI-Results.png (ex:results window)
 
