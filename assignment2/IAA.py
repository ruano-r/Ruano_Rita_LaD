from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import  ConfusionMatrixDisplay
import matplotlib.pyplot as plt

#load and unpack the files, get the relevant columns and use sklearns kappa to calculate IAA 

#substitute as needed
annotationspath="C:/Users/ritav/Desktop/VUthings/languageasdata/RuanoA2_GM_New_Annotation.txt"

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


#unpacking the lists from the function, used on a transcription file 
utterances_s1, utterances_s2, annotator1_s1, annotator1_s2, annotator2_s1, annotator2_s2=get_utterances_and_annotations(annotationspath)




all_utterances=utterances_s1 + utterances_s2
all_annotator1=annotator1_s1 + annotator1_s2
all_annotator2=annotator2_s1 + annotator2_s2



#llm_annotations_path="C:/Users/ritav/Desktop/VUthings/languageasdata/Assignment_2_LaD/llm_annotation_output.txt"

#compare for LLM annotations
# with open(llm_annotations_path,'r',encoding='utf-8') as file:
#     llm_annotations_string=file.read()
#     llm_annotations=llm_annotations_string.split('\n')


#gets the error cases
def get_errors(utterances, annos1, annos2):
    '''Finds error cases between two different annotation lists.'''
    differences=[]
    for utterance, anno1, anno2 in zip(utterances,annos1,annos2):
        if anno1 != anno2:
            info={}
            info['utterances']=utterance
            info['annotations1']=anno1
            info['annotations2']=anno2
            differences.append(info)
    return differences

#ten examples
# print('ten differences in the annotations of the two annotators were:')
# print(get_errors(all_utterances,all_annotator1,all_annotator2)[:10])
# print('ten differences in the annotations of the first annotator and the llm were:')
# print(get_errors(all_utterances,all_annotator1,llm_annotations)[:10])
# print('ten differences in the annotations of the second annotator and the llm were:')
# print(get_errors(all_utterances,all_annotator2,llm_annotations)[:10])


print('differences in the annotations of the two annotators were:')
print('\n')
print(get_errors(all_utterances,all_annotator1,all_annotator2))
# print('\n')
# print('differences in the annotations of the first annotator and the llm were:')
# print('\n')
# print(get_errors(all_utterances,all_annotator1,llm_annotations))
# print('\n')
# print('differences in the annotations of the second annotator and the llm were:')
# print('\n')
# print(get_errors(all_utterances,all_annotator2,llm_annotations))

#acts_of_speech_labels = ["statement", "question", "acknowledgement", "backchanneling", "directive", "request", "repair", "clarification","expressive","emotive","apology","greeting","goodbye","closing","other"]
new_anotation_scheme=["completion","expansion","sync","o"]

kappa_annotators=cohen_kappa_score(all_annotator1, all_annotator2, labels=new_anotation_scheme)



#kappa_a1_vs_llm=cohen_kappa_score(all_annotator1, llm_annotations, labels=acts_of_speech_labels)

#kappa_a2_vs_llm=cohen_kappa_score(all_annotator2, llm_annotations, labels=acts_of_speech_labels)

cm_annotators = confusion_matrix(all_annotator1, all_annotator2,labels=new_anotation_scheme)

#Confusion matrices 



display = ConfusionMatrixDisplay(confusion_matrix=cm_annotators,display_labels=new_anotation_scheme)
display.plot()
plt.show()

llm_annotations_path='C:/Users/ritav/Documentos/GitHub/Ruano_Rita_LaD/squib_more_code/LLM.annotations'

llm_annotations=[]

with open(llm_annotations_path,'r',encoding='utf-8') as file:
    transcription = file.readlines()
    for line in transcription:
        components=line.split('\t')
        llm_annotations.append(components[1].strip())


gold_annotations_path='C:/Users/ritav/Documentos/GitHub/Ruano_Rita_LaD/squib_more_code/all_utterances_gold.tsv'


gold_annotations=[]
with open(gold_annotations_path,'r',encoding='utf-8') as file:
    transcription = file.readlines()
    for line in transcription:
        components=line.split('\t')
        gold_annotations.append(components[1].strip())

#For LLM
cm_gold_vs_llm = confusion_matrix(gold_annotations, llm_annotations, labels=new_anotation_scheme)

display = ConfusionMatrixDisplay(confusion_matrix=cm_gold_vs_llm, display_labels=new_anotation_scheme)
display.plot()
plt.show()

kappa_gold_LLM=cohen_kappa_score(llm_annotations ,gold_annotations, labels=new_anotation_scheme)
print('cohens kappa between the LLM and the gold annotations was ', kappa_gold_LLM)

# cm_a2_vs_llm = confusion_matrix(all_annotator2, llm_annotations)

# display = ConfusionMatrixDisplay(confusion_matrix=cm_a2_vs_llm)
# display.plot()
# plt.show()

reallabels=set(all_annotator2)

print(f'The kappa value between the two annotators was of: {kappa_annotators}')
#print(f'The kappa value between the first annotator and the llm was: {kappa_a1_vs_llm}')
#print(f'The kappa value between the second annotator and the llm was: {kappa_a2_vs_llm}')


