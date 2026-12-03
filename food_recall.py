import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler
import json

import nltk
from nltk import FreqDist
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger_eng')

from nltk.util import ngrams
from nltk.tokenize import MWETokenizer
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer


df=pd.read_excel('https://docs.google.com/spreadsheets/d/e/2PACX-1vQOrFdXR3YBigXt7U3Q7O-MCsSUMdjTBhiNy6qcrf_cq4WuMVWZgAguzQls7BnSLQ/pub?output=xlsx')

"""### Overview about the dataset"""

df.info()

df.head()

print('Totoal Number of Records:',len(df))
print('Unique Recall:',df['FEI Number'].nunique())
print('Number of Unique Product Type:',df['Product Type'].nunique())
print('Unique Product Type:',df['Product Type'].unique())
# df['Event Classification'].unique()
# df['Product Classification'].unique()
print('Three Classification for both Produce and Event: Class I, Class II, Class III')
print('Number of firms involved:',df['Recalling Firm Name'].nunique())
print('Number of Ongoing Recalls:',df['FEI Number'][df['Status']=='Ongoing'].nunique())

"""### Prepare the documents for text mining
#### Totkenization, remove punctuations and drop duplicates
"""

# Retrieve the information relevant to our analysis
# Remove punctuations and drop duplicate records
def tokenize_text(n):
    tokens=nltk.word_tokenize(n)
    clean_tokens=[]
    for token in tokens:
        if token not in ['!', '"', '#', '$', '%', '&', "'", '(', ')', '*','+', ',', '-', '.', '/', ':', ';', '<', '=', '>',
                         '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|','}', '~']:
            #print(token)
            clean_tokens.append(token)
    if len(clean_tokens)==0:
        return np.nan
    else:
        result=json.dumps(clean_tokens)
        return result

df_text=df[['Reason for Recall','Event Classification','Event ID']].copy()
df_text['Reason for Recall']=df_text['Reason for Recall'].str.strip()
df_text['Event Classification']=df_text['Event Classification'].str.strip()
df_text.drop_duplicates(inplace=True)
print(len(df_text))
df_text['Reason for Recall']=df_text['Reason for Recall'].apply(tokenize_text)
df_text.drop_duplicates(inplace=True)
print(len(df_text))
df_text.dropna(inplace=True)
df_text.reset_index(drop=True,inplace=True)
df_text['Reason for Recall']=df_text['Reason for Recall'].apply(json.loads)

# Perform Train Test split
X=df_text[['Event ID','Reason for Recall']]
Y=df_text['Event Classification']
X_train,X_val,Y_train,Y_val=train_test_split(X,Y,test_size=0.2,random_state=42, stratify=Y)
X_train.reset_index(drop=True,inplace=True)
Y_train.reset_index(drop=True,inplace=True)
X_val.reset_index(drop=True,inplace=True)
Y_val.reset_index(drop=True,inplace=True)
print(X_train.shape,X_val.shape,Y_train.shape,Y_val.shape)

"""## Text Mining

### Train partition
"""

text=X_train['Reason for Recall']
flatten_text=[]
for i in range(len(text)):
    #print(i)
    flatten_text.extend(text.loc[i])
term_frequency=pd.DataFrame(FreqDist(flatten_text).most_common(),columns=['Term','Term Frequency'])
print(term_frequency)

"""### Part of Speech"""

tokens_with_pos_tags=[]
for i in text:
    #print(pos_tag(i))
    tokens_with_pos_tags.append((pos_tag(i)))

#tokens_with_pos_tags

pos_tags=[]
for i in tokens_with_pos_tags:
    #print(i)
    for item in i:
        #print(item[0],item[1])
        if item[1] not in pos_tags:
           #print(item[1])
           pos_tags.append(item[1])

"""### Lemmatization"""

lemmatizer = WordNetLemmatizer()
pos_mapping = {'NN': 'n','NNS': 'n','NNP': 'n','NNPS': 'n','VB': 'v','VBD': 'v','VBG': 'v','VBN': 'v','VBP': 'v','VBZ': 'v','JJ': 'a',
               'JJR': 'a','JJS': 'a','RB': 'r','RBR': 'r','RBS': 'r'}

all_tokens_lemmatized=[]
for token_list in tokens_with_pos_tags:
    #print(token_list)
    formatted_tokens=[]
    for token in token_list:
        #print(token[0],token[1])
        if token[1] in pos_mapping.keys():
           #print(token[0],pos_mapping[token[1]])
           #print('===============================')
           lemmatized_token=lemmatizer.lemmatize(token[0],pos_mapping[token[1]])
           #print(lemmatized_token)
           formatted_tokens.append(lemmatized_token.lower())
        else:
           #print(token[0].lower())
           formatted_tokens.append(token[0].lower())
    all_tokens_lemmatized.append(formatted_tokens)

"""## N Grams and Multi-word Terms and synonyms"""

def get_term_frequency(n):
    flatten_text=[]
    for i in n:
        #print(n.loc[i])
        flatten_text.extend(i)
    term_frequency=pd.DataFrame(FreqDist(flatten_text).most_common(),columns=['Term','Term Frequency'])
    return term_frequency

def produce_ngrams(text,ngram_value):
    if int(ngram_value) not in (2,3,4):
       raise Exception ('Unsupported ngram_value')
    ngram_token=[]
    for i in text:
        #print(i)
        result=list(ngrams(i,int(ngram_value)))
        formatted_words=[]
        if int(ngram_value)==2:
            for word in result:
                formatted_words.append(word[0]+' '+word[1])
        elif int(ngram_value)==3:
             for word in result:
                formatted_words.append(word[0]+' '+word[1]+' '+word[2])
        elif int(ngram_value)==4:
             for word in result:
                formatted_words.append(word[0]+' '+word[1]+' '+word[2]+' '+word[3])
        ngram_token.append(formatted_words)
    return ngram_token

#initial round
# bigrams
bigrams=produce_ngrams(all_tokens_lemmatized,2)
term_frequency=get_term_frequency(bigrams)
print(term_frequency.head(50))

# trigrams
bigrams=produce_ngrams(all_tokens_lemmatized,3)
term_frequency=get_term_frequency(bigrams)
print(term_frequency.head(50))

# four grams
bigrams=produce_ngrams(all_tokens_lemmatized,4)
term_frequency=get_term_frequency(bigrams)
print(term_frequency.head(50))
