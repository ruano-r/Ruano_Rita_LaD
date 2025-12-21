from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import  ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import csv
import nltk

#from assignment2.IAA import get_utterances_and_annotations
#from assignment2.IAA import get_errors

def get_utterances_and_annotations(file):
    '''
    Accesses the annotations and utterances inside text file of transcriptions, with annotations done by two annotators
    '''
    utterances_s1=[]
    utterances_s2=[]
    annotator1_s1=[]
    annotator1_s2=[]
    annotator2_s1=[]
    annotator2_s2=[]
    with open(file, 'r', encoding='utf-8') as file:
        transcription = file.readlines()
    for line in transcription:
        components=line.split('\t')
        if components[0]=='E':
            #appends the utterance if the speaker is the first one
            utterances_s1.append(components[-1].strip())
        elif components[0]=='R':
            #appends the utterance if the speaker is the second one
            utterances_s2.append(components[-1].strip())
        elif components[0]=='New_Annotation_S1':
            #appends the label if the speaker is the first one and annotator is the first
            annotator1_s1.append(components[-1].strip())
        elif components[0]=='New_annotation_S2':
            #appends the label if the speaker is the second one and annotator is the first
            annotator1_s2.append(components[-1].strip())
        elif components[0]=='New_Annotation_S1_Giulia':
            #appends the label if the speaker is the first one and annotator is the second
            annotator2_s1.append(components[-1].strip())
        elif components[0]=='New_Annotation_S2_Giulia':
            #appends the label if the speaker is the second one and annotator is the second
            annotator2_s2.append(components[-1].strip())
        else: 
            continue
        
    return utterances_s1, utterances_s2, annotator1_s1, annotator1_s2, annotator2_s1, annotator2_s2


def get_errors(utterances, annos1, annos2):
    '''Finds error cases between two different annotation lists.'''
    differences=[]
    match=[]
    for utterance, anno1, anno2 in zip(utterances,annos1,annos2):
        if anno1 != anno2:
            info={}
            info['utterances']=utterance
            info['annotations1']=anno1
            info['annotations2']=anno2
            differences.append(info)
        else:
            #creates a dict with gold labels
            info={}
            info['utterances']=utterance
            info['gold']=anno1
            match.append(info)
    return differences, match
        
             

#change as needed
annotationspath="C:/Users/ritav/Desktop/VUthings/languageasdata/RuanoA2_GM_New_Annotation.txt"

utterances_s1, utterances_s2, annotator1_s1, annotator1_s2, annotator2_s1, annotator2_s2=get_utterances_and_annotations(annotationspath)




all_utterances=utterances_s1 + utterances_s2
all_annotator1=annotator1_s1 + annotator1_s2
all_annotator2=annotator2_s1 + annotator2_s2

#for LLM
print(all_utterances)

differences, match= get_errors(all_utterances,all_annotator1,all_annotator2)

#gets differing cases utterances
utterances_disagreement=[]

for item in differences :
    utterances_disagreement.append(item['utterances'])


#attributes error cases a gold label, manually set
agreedlabels=['expansion','o','completion','expansion','expansion','expansion']

#corrects the labels 

corrected=[]

for utterance, label in zip(utterances_disagreement,agreedlabels):
        info={}
        info['utterances']=utterance
        info['gold']=label
        corrected.append(info)
        

#joins the two lists of dictionaries of utterances and labels

gold=match+corrected

#finds only the CCs and writes them to a doc 

# with open("utterances_gold.tsv", "w", encoding="utf-8", newline="") as file:
#     writer = csv.writer(file, delimiter="\t")
#     for item in gold:
#        if item['gold'] != 'o':
#             writer.writerow([item["utterances"], item["gold"]])
#        else:
#            continue
       
#gold annotated file with all utterances

# with open("all_utterances_gold.tsv", "w", encoding="utf-8", newline="") as file:
#     writer = csv.writer(file, delimiter="\t")
#     for item in gold:
#         writer.writerow([item["utterances"], item["gold"]])

CCs_gold_path='C:/Users/ritav/Documentos/GitHub/Ruano_Rita_LaD/squib_more_code/utterances_gold.tsv'

cc_gold=[]

with open(CCs_gold_path,'r',encoding='utf-8') as file:
    transcription = file.readlines()
    for line in transcription:
        components=line.split('\t')
        cc_gold.append(components[-1].strip())

fdist = nltk.probability.FreqDist(cc_gold)
fdist.plot(30)
plt.show()
