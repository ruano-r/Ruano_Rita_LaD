#Rita Ruano


import re
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk import Text


#change if needed
absolute_path_to_parent_directory='C:/Users/ritav/Desktop/VUthings/languageasdata/Assignment_1_ELAN_files/'

file_section_one='EandR_trimmed_1.txt'
file_section_two='EandR_trimmed_2.txt'

full_path_section_one=absolute_path_to_parent_directory+file_section_one
full_path_section_two=absolute_path_to_parent_directory+file_section_two

def get_utterances(file):
    '''
    Accesses the utterances inside text files of transcriptions
    '''
    utterances=[]
    with open(file, 'r', encoding='utf-8') as file:
        transcription = file.read()
    for line in transcription.split('\n'):
        #some lines are empty, checks if they are not before appending
        if line != '':
            utterances.append(line)
    return utterances

#gets utterances of each of the documents
utterances_one=get_utterances(full_path_section_one)
utterances_two=get_utterances(full_path_section_two)
#joins them into a single list of utterances
all_utterances=utterances_one+utterances_two


def remove_laughs_pauses_comments(list_of_utterances):
    '''
    Removes instances of laughter between words, pauses, and comments, all of which are inside of parenthesis
    '''
    clean_utterances=[]
    for utterance in list_of_utterances:
        #substitutes all parenthesis with items inside by nothing
        clean_utterance=re.sub(r'\(.*\)', '', utterance)
        clean_utterances.append(clean_utterance)
    return clean_utterances


tokenizable_utterances=remove_laughs_pauses_comments(all_utterances)

#gets the tokens keeping them inside of their sentence boundaries
tokens_in_utterances=[]
for utterance in tokenizable_utterances:
    utterance_tokens=nltk.word_tokenize(utterance)
    tokens_in_utterances.append(utterance_tokens)

no_sentence_boundaries=[]
for list_of_tokens in tokens_in_utterances:
    for token in list_of_tokens:
        no_sentence_boundaries.append(token)




def no_special_characters_in_tokens(tokens):
    '''
    Removes special characters used for annotation from tokens
    '''
    special_chars = special_chars = ['↓', '$', '°', '?', '!', ',', '.', '<', '>', '↑',':','[',']']
    cleaned = []
    #loops through tokens and then through each character to remove the special characters
    for token in tokens:
        clean_token = ''
        for character in token:
            if character not in special_chars:
                clean_token = clean_token + character
        #keeps token only if it is not empty
        if clean_token!='':
            cleaned.append(clean_token)
    
    return cleaned


no_punct_tokens=no_special_characters_in_tokens(no_sentence_boundaries)

#removing caps
lower=[]
for token in no_punct_tokens:
    lower.append(token.lower())
    

#Word frequency distribution
fdist = nltk.probability.FreqDist(lower)
fdist.plot(30)
plt.show()

#number of tokens
print(f'The amount of tokens is of{len(lower)}')
print(f'The amount of types is of{len(set(lower))}')

#Type-token ratio (TTR)
ttr = len(set(lower)) /  len(lower)
print('The TTR is:', ttr)

#Sentence length
lengths=[]
for utterance in tokens_in_utterances:
    lengths.append(len(utterance))
    
average=sum(lengths)/len(lengths)
print('The average sentence lenght is:', average)



stop_words = set(stopwords.words('english'))
stopwords_list = []
content_words = []




for token in lower:
    if token in stop_words:
        stopwords_list.append(token)
    else:
        content_words.append(token)

proportion_stopwords=len(stopwords_list)/len(lower)
proportion_content=len(content_words)/len(lower)


extra_cleaning=[]

for word in content_words:
    if word not in ['uhm','tsk','oh','uh','heh','hhh','\'','eah','\'s']:
        extra_cleaning.append(word)
        
        
        
fdist = nltk.probability.FreqDist(extra_cleaning)
fdist.plot(30)
plt.show()



print(f'The proportion of stopwords is:{proportion_stopwords}, while the proportion of content words is: {proportion_content}')

#Discourse markers
likecounts=lower.count("like")
reallycounts=lower.count("really")
yeahcounts=lower.count("yeah")  

print(f'The number of like tokens was: {likecounts}.\n The number of really tokens was: {reallycounts}.\n The number of yeah tokens was: {yeahcounts}')

#Speaker comparison
print('The plain text file did not include information about the speakers. ')


#concordance, exploring words in context

text_obj_lower = Text(lower)
print('the following are the contexts in which the word no appeared in the data set')
print(text_obj_lower.concordance('no'))

print('the following are the contexts in which the word yeah appeared in the data set')
print(text_obj_lower.concordance('yeah'))