from conllu import *
import json
from general_utils import *

from syntagrusbin import *
    
from models import *
import joblib
import os

import argparse

class ReqProcessor:
    def __init__(self,directory,unk_token='_'):
        self.directory=directory
        self.unk_token=unk_token

        config=f'{self.directory}/0.json'
        with open(config,encoding='utf-8') as f:
            config=json.load(f)

        self.bin_=SynTagRusBinarizer(use_bert=config["use_bert"],bert_name=config["bert_name"], batch_size=2,
                                    unk_token= config["unk_token"], use_head= config["use_head"], predict_head = False,
                                    use_pos= config["use_pos"], use_morph= config["use_morph"], use_sentenceemb= config["use_sentenceemb"],
                                    use_s_no= config["use_s_no"], use_distance= config["use_distance"], binary= config["binary"], sentence_batch=1
                                    )

        self.w1=''
        self.w2=''
        self.rel=''

    def convert_dict(self,d):
        #[{Animacy:INAN},...]
        elems=[]
        for elem in d:
            elems.append(f'{elem}={d[elem]}')
        return '|'.join(elems)

    def convert_request(self,req):

        lines=[]
        lines.append(f"# text = {req['sentence']}")
        curr_p=1
        words=req['wordPositions']
        root_pos=0
        w1=[]
        w2=[]

        empty_template='\t'.join([self.unk_token]*9)

        for word in words:
            #word=word[0] #is list necessary? no
            if 'dep_word' in word or 'main_word' in word:
                feats=word['FEAT'][1:] #not vlear
                if len(feats)==0:
                    feats=self.unk_token
                else:
                    feats=self.convert_dict(feats)
                w=[curr_p,word['word'],self.unk_token,word['FEAT'][0],self.unk_token,feats,0,word['link'],self.unk_token,self.unk_token]
                if 'dep_word' in word.keys() and word['dep_word']:
                    w1=w
                    self.w1=word['word']
                    self.rel=word['link']
                elif 'main_word' in word.keys() and word['main_word']:
                    root_pos=curr_p
                    w[-3]=self.unk_token
                    w2=w
                    self.w2=word['word']
                    
            else:
                header=f"{curr_p}\t"
                header+=empty_template
                lines.append(header)
            curr_p+=1

        w1[6]=root_pos

        w1=[str(x) for x in w1]
        w2=[str(x) for x in w2]

        lines.append('\t'.join(w1))
        lines.append('\t'.join(w2))
        return lines

    def to_conllu(self,lines,all_features=None,all_rel=None,all_pos=None,all_words=None):

        d=ConlluDataset(self.unk_token)
        d.compute_from_lines(lines)

        '''
        self.all_features={}
        self.all_words=[]
        self.all_pos=[]
        self.all_rel=[]

        '''
        if all_features:
            d.all_features=all_features

        if all_rel:
            d.all_rel=all_rel

        if all_pos:
            d.all_pos=all_pos

        if all_words:
            d.all_words=all_words #if bag of words

        #all_rel - load from bow (sum)
        #all_features - bow_0
        #all_pos - same

        return d


    def bin_conllu(self,con_req,masks=None):
        if not masks:
            raise ValueError("pass rel mask as parameter")

        self.bin_.load_data(con_req)
        
        self.bin_.all_rel=masks
        self.bin_.data.all_rel=masks
        self.bin_._bag_of_words_rel_cache_init()
        self.bin_.generate_dataset(ratio=0)
        #print(masks)

        return self.bin_.sources


    def evaluate(self,req_bin,model_idx):
        model=joblib.load(self.directory+f'/{model_idx}_model.pth')
        scaler=joblib.load(self.directory+f'/{model_idx}_scaler.pkl')
        model.scaler=scaler
        result=model.predict_proba(req_bin)
        result_class=model.predict(req_bin)
        #target_idx - idx of given rel, relative, not global
        self.bin_.sources=[]
        self.bin_.targets=[]
        return result,result_class

    def one_request(self,request):

        lines=self.convert_request(request)
        n_pred,idx=find_idx(self.rel,self.directory)
        

        bow=f'{self.directory}/{n_pred}_bow.json'
        with open(bow,encoding='utf-8') as f:
            bow=json.load(f)

        config=f'{self.directory}/{n_pred}.json'
        with open(config,encoding='utf-8') as f:
            config=json.load(f)

        #print(config)
        #print(idx)


        all_features=None
        all_rel=bow['all_rel']
        all_pos=None
        all_words=None

        if config['use_pos']:
            all_pos=bow['all_pos']
        if config['use_morph']:
            all_features=bow['all_features']
        if not config['use_bert']:
            all_words=bow['all_words']


        res=self.to_conllu(lines,all_features,all_rel,all_pos,all_words)
        src=self.bin_conllu(res,bow['all_rel'])
        #print(src)

        vector=self.evaluate(src,n_pred)
        #print(vector)
        pred='Nothing'
        out_idx=0
        #print(vector[1][0])
        if vector[1][0]!=0:
            out_idx=vector[1][0]-1
            pred=config['outputs'][str(out_idx)]
        
        return vector[0][0][idx+1],self.w1,self.w2,self.rel,pred



if __name__=="__main__":
    '''with open('req.json',encoding='utf-8') as f:
        request=json.load(f)'''

    parser=argparse.ArgumentParser(description='Request processor')
    parser.add_argument('-m','--model', type=str, default=None, help='Model directory')
    parser.add_argument('-p','--pipe', type=str,default=None, help='Pipe path')
    parser.add_argument('-s','--stop', type=str, default=None,help='Stop sequence')
    args=parser.parse_args()

    directory=args.model
    if not directory:
        directory=input('model directory: ')
    pipe_p=args.pipe
    if not pipe_p:
        pipe_p=input('pipe path: ')
    stop_seq=args.stop
    if not stop_seq:
        stop_seq=input('stop sequence: ')

    

    pr=ReqProcessor(directory)

    if os.path.exists(pipe_p):
        os.unlink(pipe_p)

    os.mkfifo(pipe_p)
    print('ready')
    while True:
        with open(pipe_p,"r") as pipe:
            request=pipe.read()

        if request.strip()=='':
            continue
        
        if request==stop_seq:
            break
        
        else:
            try:
                request=json.loads(request)
                res=pr.one_request(request)
                print(f"The probability of words {res[1]} and {res[2]}'s dependency to be {res[3]} is {res[0]:5f}. Predicted class is {res[4]}")
            except json.decoder.JSONDecodeError:
                print(f'Wrong request format: the current request is {request}')

    os.unlink(pipe_p)
    pr.bin_._unload_bert()