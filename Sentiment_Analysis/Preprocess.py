''' Preproceessing is the procees of cleaning the review text by removing HTML tags, 
special tagss,converting into lowercase, tokenizing into workds and lammetizing to the base 
form(verbal) and join back the words to get the clean sentence before training the model. '''

import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer 

#nltk.download("stopwords") - nltk gives only the tools but not the data so we need to downloaf it
#nltk.download("wordnet")
#nltk.download("omw-1.4"

def preprocess_review(text):
    # Remove HTML tags 
    text = re.sub('<.*?>', '', text)
    #Removing the special charecters except the alphanumerics and underscore
    text = re.sub(r'[^a-zA-Z0-9_]', ' ', text)
    # Converting into lowercase
    text = text.lower()
    # Tokenize - using split method to split the sentence into words
    words = text.split()
    # Remove stopwords -example of stop words are "the"."a","is","are" etc 
    # #which do not add much meaning to the sentence and not useful to predict the sentiment
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if word not in stop_words]
    # Lemmatize - using wordnetlemmatizer to convert the word to base form
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word,'v') for word in filtered_words]
    # Join the words back into a sentence
    text = ' '.join(words)
    return text