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

pd.set_option('display.max_colwidth', None)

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
           formatted_tokens.append(lemmatized_token.lower().strip())
        else:
           #print(token[0].lower())
           formatted_tokens.append(token[0].lower().strip())
    all_tokens_lemmatized.append(formatted_tokens)

"""## N Grams, Multi-word Terms, synonyms and Stop words"""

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

# after few rounds of n grams, identify the frequent words that doesn't provide a lot of information and added it to stop words list first
stop_words=['the','a','an','who','which','whom','when','whose','be','that','this','it','if','there','to','they',"''",'as','by','because','at',
            'and','or',"'s",'than','in','on','for','due','but','inc.',"``",'and/or','after','their','these','between','where','other','its',
            'while','through','of','with','from','instead','become','mm','should','also','following','however','place','per','x','llc',
            'medtronic','ph','therefore','both','need','diameter','siemens','oz','ml','bd','one','into','two','piror','month','brand','such',
            'select','three','upon','notification','before','either','recently','mg','aware','boston','previously','obtain','elsewhere','actually',
            'whereby','use','regard','unit','give','subsequent','ask','observe','relate','mcg','advia centaur','united states','new york',
            'advia centaur','exp 5/1/2014','york state','exp 5/20/2014','ge healthcare','have','recall','contain','find','firm','find',
            'receive','identify','include','initiate','information','data']
stop_words=set(stop_words)

all_tokens_lemmatized_stop_word_removed=[]
for i in all_tokens_lemmatized:
    #print(i)
    cleaned_token_list=[]
    for item in i:
        if item not in stop_words:
           #print(item)
           cleaned_token_list.append(item)
    all_tokens_lemmatized_stop_word_removed.append(cleaned_token_list)

# ndc National Drug Code
# construct the multi_word_terms on all tokens first, after few rounds, add the stop words to improve the result to find meaningful terms
multi_word_terms=[('human', 'cornea'), ('expiry', 'date'), ('do', 'not', 'meet', 'specification'), ('active', 'ingredient'), ('foreign', 'material'),
('exp', 'date'), ('source', 'plasma'), ('risk', 'factor'), ('blood', 'product', 'collect', 'ineligible', 'donor'),
('blood', 'product', 'do', 'not', 'meet', 'acceptable', 'product', 'specification'), ('quality', 'control', 'test'),
('department', 'agriculture'), ('listeria', 'monocytogenes', 'contamination'), ('platelet', 'product'),
('do', 'not'), ('creutzfeldt-jakob', 'disease'), ('lot', 'number'), ('red', 'blood', 'cell', 'product'), ('evidence', 'infection'),
('wbc', 'count', 'not', 'perform'), ('unacceptable', 'temperature'), ('software', 'update'), ('adverse', 'event'), ('negative', 'bias'),
('presence', 'particulate'), ('peanut', 'butter'), ('do', 'not', 'declare'), ('box', 'label'), ('superpotent', 'drug'),
('false', 'positive', 'result'), ('peanut', 'protein'), ('not', 'meet', 'specification'), ('lack', 'assurance', 'sterility'),
('ingredient', 'statement'), ('patient', 'sample'), ('malarial', 'endemic', 'area'), ('test', 'positive'), ('e.', 'coli'),
('blood', 'product', 'collect', 'donor', 'risk', 'variant', 'creutzfeldt-jakob', 'disease', 'vcjd'),
('leukoreduced', 'red', 'blood', 'cell'), ('ge', 'healthcare'), ('software', 'defect'), ('pathogen', 'reduced'),
('leukocyte', 'reduce', 'not', 'test', 'verify', 'white', 'blood', 'cell', 'count'), ('potential', 'safety', 'issue'),
('false', 'positive'), ('compromise', 'sterility', 'collection', 'system'), ('not', 'meet'),
('blood', 'product'), ('red', 'blood', 'cell', 'leukocytes', 'reduced'), ('compromise', 'sterility'), ('presence', 'foreign', 'substance'),
('visual', 'inspection', 'not', 'perform'), ('metal', 'fragment'), ('power', 'supply'), ('510', 'k'), ('hcl', 'tablet'), ('yellow', '5'),
('within', '12'), ('infusion', 'pump'), ('can', 'not'), ('particulate', 'matter'), ('disease', 'vcjd'), ('sterile', 'barrier'),
('not', 'adequately'), ('subpotent', 'drug'), ('product', 'may', 'contaminate'), ('raw', 'material'), ('collect', 'donor', 'travel'),
('quality', 'control', 'qc'), ('incorrect', 'expiration', 'date'), ('catalog', 'number'), ('circuit', 'board'),
('potential', 'contaminate'),  ('product', 'specification'), ('fda', 'analysis'),
('product', 'label'), ('customer', 'complaint'), ('leukocytes', 'reduced'), ('fd', 'c'), ('software', 'version'),
('clinical', 'evidence', 'infection', 'relevant', 'communicable', 'disease', 'agent'), ('impurities/degradation', 'specification'),
('exp', '5/1/2014'), ('plateletpheresis', 'product'), ('package', 'label'), ('ultrasound', 'system'), ('potential', 'risk'), ('york', 'state'),
('ice', 'cream'), ('marketed', 'without', 'approved'),  ('not', 'properly'), ('listeria', 'monocytogenes'),
('test', 'result'), ('platelet', 'count'), ('leukocyte', 'reduce'), ('out', 'specification'), ('part', 'number'), ('serial', 'number'),
('exp', '5/20/2014'), ('failed', 'impurities/degradation', 'specifications'), ('blood', 'products'),
('presence', 'foreign', 'tablets/capsules'), ('variant', 'creutzfeldt-jakob', 'disease'), ('salmonella', 'contamination'), ('shut', 'down'),
('blood', 'product', 'collect', 'donor'), ('blood', 'product', 'collect', 'donor', 'donor', 'suitability', 'not', 'adequately', 'determine'),
('collect', 'donor'), ('software', 'error'), ('software', 'anomaly'), ('donor', 'donor'), ('not', 'declare'),
('lack', 'sterility', 'assurance'), ('dissolution', 'specification'),
('consider', 'increase', 'risk', 'variant', 'creutzfeldt-jakob', 'disease', 'vcjd'),
('low', 'platelet', 'count'), ('acceptable', 'product', 'specification'), ('dietary', 'supplement'), ('donor', 'eligibility'), ('can', 'lead'),
('stability', 'test'), ('blood', 'pressure'), ('initiate', 'voluntary'), ('potentially', 'lead'), ('donor', 'eligibility', 'determination'),
('collect', 'ineligible', 'donor'), ('follow', 'up'), ('not', 'perform'), ('product', 'code'), ('defective', 'container'),
('stainless', 'steel'), ('gluten', 'free'), ('not', 'adequately', 'determine'), ('delivery', 'system'), ('during', 'surgery'),
('product', 'may'), ('recover', 'donor'), ('over', 'time'), ('shelf', 'life'),
('labeling', 'incorrect', 'missing'), ('blood', 'product', 'label'),
('travel', 'malarial', 'endemic', 'area'), ('dark', 'chocolate'), ('presence', 'foreign'), ('labeling', 'label', 'mixup'),
('clinical', 'evidence', 'infection'), ('cross', 'contamination'), ('not', 'test', 'verify', 'white', 'blood', 'cell', 'count'),
('not', 'meet', 'product', 'specification'), ('product', 'package'), ('may', 'potentially', 'mislabeled'), ('can', 'result'),
('potential', 'contaminate', 'listeria', 'monocytogenes'), ('red', 'blood', 'cell'), ('can', 'cause'), ('certain', 'lot'), ('soybean', 'oil'),
('blood', 'product', 'collect', 'donor', 'donor', 'suitability'), ('do', 'not', 'list'), ('physical', 'examination'), ('new', 'york'),
('allergic', 'reaction'), ('blood', 'product', 'collect', 'donor', 'travel', 'malarial', 'endemic', 'area'), ('could', 'potentially'),
('presence', 'particulate', 'matter'), ('affected', 'product'), ('red', '40'), ('increase', 'risk', 'variant', 'creutzfeldt-jakob'),
('potential', 'salmonella', 'contamination'), ('microbial', 'contamination'), ('relevant', 'communicable', 'disease'), ('soy', 'lecithin'),
('do', 'not', 'meet'), ('suitability', 'donate'), ('do', 'not', 'match'), ('expiration', 'date'), ('affected', 'lot'), ('quality', 'control'),
('ingredient', 'list'), ('sodium', 'chloride'), ('donor', 'suitability'), ('donor', 'eligibility', 'screening'), ('contaminate', 'salmonella'),
('clostridium', 'botulinum'), ('contaminate', 'listeria', 'monocytogenes'), ('leukoreduced', 'apheresis'),
('donor', 'suitability', 'not', 'adequately', 'determine'), ('instructions', 'ifu'), ('software', 'issue'), ('field', 'action'),
('residual', 'wbc', 'count'), ('set', 'screw'), ('failed', 'dissolution', 'specifications'), ('error', 'message'), ('drill', 'bit'),
('marketed', 'without', 'approved', 'nda/anda'), ('21', 'cfr'), ('could', 'lead'), ('may', 'contaminate', 'salmonella'),
('apheresis', 'platelets'), ('will', 'not'), ('potential', 'contamination'), ('united', 'states'), ('lack', 'assurance'),
('medical', 'history'), ('risk', 'variant', 'creutzfeldt-jakob', 'disease', 'vcjd'),
('platelet', 'yield', 'do', 'not', 'meet', 'specification'), ('ineligible', 'donor'), ('medical', 'device'),
('white', 'blood', 'cell', 'count'), ('donor', 'travel'), ('advia', 'centaur'), ('patient', 'result'),
('microbial', 'contamination', 'non-sterile', 'products'), ('communicable', 'disease'), ('cgmp', 'deviations'), ('potentially', 'mislabeled'),
('variant', 'creutzfeldt-jakob'), ('blue', '1'), ('potential', 'contamination', 'salmonella'), ('error', 'code'), ('red', 'blood', 'cells'),
('product', 'labeling'), ('fda', 'inspection'), ('incorrectly', 'label'), ('false', 'negative', 'result'),
('variant', 'creutzfeldt-jakob', 'disease', 'vcjd'), ('may', 'not'), ('blood', 'product', 'collect', 'donor', 'suitability'),
('chemical', 'contamination'), ('manufacturing', 'process'), ('yellow', '6'), ('foreign', 'object'), ('leukoreduced', 'apheresis', 'platelets'),
('vitamin', 'd'), ('time', 'point')]

# for i in a:
#     print(tuple(i.split(' ')))

synonyms={'red blood cells':'red blood cell','contaminate listeria monocytogenes':'listeria monocytogenes contamination',
          'blood products':'blood product','products':'product','systems':'system','leukocytes reduced':'leukoreduced',
          'leukocyte reduce':'leukoreduced','red blood cell leukocytes reduced':'leukoreduced red blood cell',
          'specifications':'specification','foods':'food','failed':'fail','variant creutzfeldt-jakob':'variant creutzfeldt-jakob disease vcjd',
          'may have potentially mislabeled':'may potentially mislabeled','donor donor':'donor'}

mwe_tokenizer = MWETokenizer(multi_word_terms, separator=' ')

tokens_multi_words=[]
for i in all_tokens_lemmatized_stop_word_removed:
    #print(i)
    tokens_multi_words.append(mwe_tokenizer.tokenize(i))

multi_words_tokens_with_synonyms=[]

for i in tokens_multi_words:
    standardized_tokens=[]
    for item in i:
        if item in synonyms.keys():
           #print(synonyms[item])
           standardized_tokens.append(synonyms[item])
        else:
           #print(item)
           standardized_tokens.append(item)
    multi_words_tokens_with_synonyms.append(standardized_tokens)


multi_words_tokens_with_synonyms_stop_word_removed=[]
for i in multi_words_tokens_with_synonyms:
    #print(i)
    cleaned_token_list=[]
    for item in i:
        if item not in stop_words:
           #print(item)
           cleaned_token_list.append(item)
    multi_words_tokens_with_synonyms_stop_word_removed.append(cleaned_token_list)

term_frequency=get_term_frequency(multi_words_tokens_with_synonyms_stop_word_removed)
print(term_frequency.head(50))
#print(term_frequency[50:100])
#print(term_frequency[100:150])
#print(term_frequency[150:200])
#print(term_frequency[200:250])
#print(term_frequency[250:300])
#print(term_frequency[300:350])
#print(term_frequency[350:400])
#print(term_frequency[400:450])
#print(term_frequency[450:500])
#print(term_frequency[500:550])
#print(term_frequency[550:600])

#second round
# bigrams
bigrams=produce_ngrams(multi_words_tokens_with_synonyms_stop_word_removed,2)
term_frequency=get_term_frequency(bigrams)
print(term_frequency.head(50))
#print(term_frequency[50:100])
#print(term_frequency[100:150])
#print(term_frequency[150:200])
#print(term_frequency[200:250])
#print(term_frequency[250:300])
#print(term_frequency[300:350])
#print(term_frequency[350:400])
#print(term_frequency[400:450])
#print(term_frequency[450:500])
#print(term_frequency[500:550])
#print(term_frequency[550:600])

# trigrams
bigrams=produce_ngrams(multi_words_tokens_with_synonyms_stop_word_removed,3)
term_frequency=get_term_frequency(bigrams)
print(term_frequency.head(50))

# four grams
bigrams=produce_ngrams(multi_words_tokens_with_synonyms_stop_word_removed,4)
term_frequency=get_term_frequency(bigrams)
print(term_frequency.head(50))

"""### Remove Rare Terms"""

# check the frequency and find rare terms
term_frequency=get_term_frequency(multi_words_tokens_with_synonyms_stop_word_removed)
print(term_frequency)

term_frequency.set_index('Term',inplace=True)
rare_terms=list(term_frequency[term_frequency['Term Frequency']<=10].index)
rare_terms=set(rare_terms)

multi_words_tokens_with_synonyms_stop_word_rare_term_removed=[]
for i in multi_words_tokens_with_synonyms_stop_word_removed:
    #print(i)
    clean_word=[]
    for word in i:
        if word not in rare_terms:
           #print(word)
           clean_word.append(word)
    multi_words_tokens_with_synonyms_stop_word_rare_term_removed.append(clean_word)

"""### Remove Numbers from the tokens"""

tokens_for_analysis=[]
for i in multi_words_tokens_with_synonyms_stop_word_rare_term_removed:
    #print(i)
    clean_words=[]
    for token in i:
        if ('.' in token) and (token.replace('.','').isdigit()==True):
            continue
        elif token.isdigit()==True:
            continue
        else:
            clean_words.append(token)
    tokens_for_analysis.append(clean_words)
