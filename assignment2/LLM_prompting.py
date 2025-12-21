from langchain_ollama import ChatOllama
import csv
from datetime import datetime
import pandas as pd


acts_of_speech_labels = ["statement", "question", "acknowledgement", "backchanneling", "directive", "request", "repair", "clarification","expressive","emotive","apology","greeting","goodbye","closing","other"]

class LLMAnnotator:
    
    def __init__(self, definitions , model="qwen3:0.6b", labels=acts_of_speech_labels, examples=[], max_context=5):
        
        self._client = ChatOllama(
            model=model,
            think=False,
            temperature= 0.0,
            #num_predict = 20, ## max number of tokens to predict
        )
        self._max_context = max_context
        self._history = []
        self._instruct = []
        self.create_label_instruct(labels, examples,definitions)

    def create_label_instruct(self, labels =[], examples=[], definitions=[]):
        self._instruct = [{"role": "system", "content": "You are an intelligent assistant."}]
        self._instruct.append({"role": "system", "content": "You will receive utterances from a conversation as Input in TSV format."})
        self._instruct.append({"role": "system", "content": "You need to determine the speech act of the last utterance."})
        self._instruct.append({"role": "system", "content": "Only use one of the following labels:{}.".format(str(labels))})
        self._instruct.append({"role": "system", "content": "Only determine the speech act of LAST utterance, use the preceding utterances as context."})
        self._instruct.append({"role": "system", "content": "Output the most appropriate label in TSV format."})
        self._instruct.append({"role": "system", "content": "Do not output anything else."})
        
        self._instruct.append({"role": "system", "content": f"these are some definitions of each label:{definitions}"})
        
        if examples:
            self._instruct.append({"role": "system", "content": "Here are a few examples:"})
            for example in examples:
                self._instruct.append({"role": "user", "content": example["Input"]})
                self._instruct.append({"role": "system", "content": example["Output"]})
        print("My instructions are:", self._instruct)
        

    def annotate_conversation(self, input=[]):
        report = 5
        annotations = []
        counter = 0
        start = datetime.now()
        previous = start
        print("Annotating a conversation with {} utterances".format(len(input)))
        for text in input:
            print(text)
            annotation = self.annotate(text)
            annotations.append(annotation)
            print(annotation)
            counter+=1
            if counter % report == 0:
                now  = datetime.now()
                print('Processed', report, 'in', (now - previous).seconds, 'seconds')
                print("Processed", counter, "turns in total out of", len(input))
                previous = now
        return annotations
  
    def annotate(self, utterance):
        annotation ={}
        self._history.append({"role": "user", "content": "Input: {}".format(utterance)})

        ## if the history exceeds the maximum context length, we trim it by one
        if len(self._history)>self._max_context:
            self._history = self._history[1:]
    
        prompt = self._instruct+self._history
        response = self._client.invoke(prompt)
        
        ### We need to remove the <think></think> part from the output
        end_of_think = response.content.find("</think>")
        answer = response
        if end_of_think>0:
            think = response.content[:end_of_think+8]
            answer = response.content[end_of_think+8:].replace("\n", "")
        annotation={"Input": utterance, "Output": answer}
        return annotation

if __name__ == "__main__":
    acts_of_speech_labels = ["statement", "question", "acknowledgement", "backchanneling", "directive", "request", "repair", "clarification","expressive","emotive","apology","greeting","goodbye","closing","other"]
    
    input = ["I am very happy", "I am surprised", "What can I do about it?", "Now I am having real fun.", "It make me sad and depressed", "Sorry to hear that"]
    examples = [{"Input": "it was raining that day", "Output": "statement"}, 
                {"Input": "was that before your trip?", "Output": "question"},
                {"Input": "yes, in June.", "Output": "answer"},
                {"Input": "right", "Output": "aknowledgement"},
                {"Input": "yeah mm-hmm", "Output": "backchanneling"},
                {"Input": "remind me what we did first", "Output": "directive"},
                {"Input": "remind me what we did first", "Output": "request"},
                {"Input": "no, I meant the following week.", "Output": "repair"},
                {"Input": "wait, who was there?", "Output": "clarification"},
                {"Input": "that was hilarious!", "Output": "expressive"},
                {"Input": "ugh I hated that part", "Output": "emotive"},
                {"Input": "sorry, I forgot about that.", "Output": "apology"},
                {"Input": "hey!", "Output": "greeting"},
                {"Input": "okay, see you later!", "Output": "goodbye"},
                {"Input": "talk soon", "Output": "closing"},
                {"Input": "heh hhh uh hmm", "Output": "other"}]
    
    
    
    definitions={"statement": "Provides information, description, or opinion.", 
                "question": "Requests information or clarification. ",
                "answer": "Responds directly to a question or confirmation request.",
                "backchanneling": "Signals attention, understanding, or agreement without advancing content.",
                "directive": "Seeks an action, clarification, or response from the interlocutor. ",
                "clarification": "Corrects or reformulates previous speech, or requests clarification.",
                "expressive": "Conveys emotional stance, evaluation, or affective reaction.",
                "apology": "Acknowledges fault or expresses regret. ",
                "greeting": "Opens interaction or marks social connection. ",
                "goodbye": "Signals the end of the interaction or transition away from topic.'",
                "other": "Does not fit the categories above (e.g., laughter, filler noises, unintelligible speech)."}
                                                                                                    
    
    llm_annotator  = LLMAnnotator(definitions,labels=acts_of_speech_labels, examples=examples, max_context=3)
    
    #change for relevant tsv file
    fileabsolutepath='C:/Users/ritav/Desktop/VUthings/languageasdata/Assignment_2_LaD/RuanoA2_GM_no_annotations.txt'
    
    #used to create the sampel file
    #df = pd.read_csv(fileabsolutepath, sep='\t')
    #sample_df = df.sample(n=10)
    sample_file = 'C:/Users/ritav/Desktop/VUthings/languageasdata/Assignment_2_LaD/RuanoA2_GM_sample.txt'
    #sample_df.to_csv(sample_file, sep='\t', index=False)
    
    with open(sample_file,'r',encoding='utf-8') as input:
        utterances=input.readlines()
    
    
    texts=[]
    for utterance in utterances:
        components=utterance.split('\t')
        texts.append(components[-1])
        

   
    predictions= llm_annotator.annotate_conversation(texts)


    llm_predicted_labels = []
    
    
    
    
    for anno in predictions:
        ## By default the value is None
        llm_label = None
        if 'Output' in anno:
            prediction = anno['Output']
            for label in acts_of_speech_labels:
                if label in prediction:
                    ### We found a valid label so we replace None by the label
                    llm_label = label
        llm_predicted_labels.append(llm_label)
    print('Clean list of predictions for the subset', llm_predicted_labels)
    
    
    with open('C:/Users/ritav/Desktop/VUthings/languageasdata/Assignment_2_LaD/sample_output.txt','a') as file:
        for label in llm_predicted_labels:
            file.write(label + '\n')