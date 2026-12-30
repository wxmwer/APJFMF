# Code for paper *Your Profile Reveals Your Traits in Talent Market: An Enhanced Person-Job Fit Representation Learning* 
## Authors: Xinmin Wang, Chongzhi Rao, Ling Jian

# Requirements

if you want to run **the whole project**, you need to require the following environments:

```
python: 3.10
pytorch==2.1.1+cu121
transformers==4.24.0
pandas==1.5.3
gensim==4.3.0
scikit-learn==1.5.2
jieba==0.42.2
paddleocr>=2.0.1
lanms-neo==1.0.2
PyMuPDF==1.19.0
PaddlePaddle
shapely
scikit-image
imgaug
pyclipper
lmdb
tqdm
numpy
visualdl
rapidfuzz
opencv-python
opencv-contrib-python
cython
lxml
premailer
openpyxl
attrdict
Polygon3
```

If you only need to run the **feature representation part**, you need to configure the following environment:
```
pytorch==2.1.1+cu121
transformers==4.24.0
pandas==1.5.3
gensim==4.3.0
scikit-learn==1.5.2
jieba==0.42.2

```

If you want to **structure and parse resumes**, you need to have the following environment:
```
paddleocr>=2.0.1
lanms-neo==1.0.2
PyMuPDF==1.19.0
PaddlePaddle
shapely
scikit-image
imgaug
pyclipper
lmdb
tqdm
numpy
visualdl
rapidfuzz
opencv-python
opencv-contrib-python
cython
lxml
premailer
openpyxl
attrdict
Polygon3
```


## File Structure

The following is the structure of the entire code, you can put the corresponding data into the corresponding folder to perform the required tasks.

```
dataset/
├── raw_data.csv            # <resume_id, job_id, label> pairs
├── {train/valid/test}.dataset  # SimCSE and DeepFM representation
├── dataset.py             # get {train/valid/test}.dataset
model/
├── APJFMF.py              # main model of this paper

dataprocess/
├── negtive_sampling.py    # negtive sampling process
├── entity_processing.py   # basic process for entities
crawl/
├── qs_crawl_data.csv      # Crawl results for Chinese schools scores
PaddleOCR/
├── download_from_url.py   # download Original Resume (multi file formats)
├── word2pdf.py            # Recognition of word documents, if not recognized then to Pdf
├── pdf2img.py             # Pdf batch convert to image
├── imgOCR.py              # PaddleOCR process
├── regular.py             #regular expression
SimCSE/
├── simcse_train.py        # train SimCSE model
├── BERT/bert_wwm_ext_chinese_pytorch  # BERT chinese pretrained model
├── BERT/bert-base-cased  # BERT pretrained model for Hugging-face dataset
SkillNER/
├── skill_extract_job.py   # job skill entity extract
├── resume_extract_job.py  # resume skill entity extract
baselines/
├── stopwords/chinese_stopword.txt    # chinese stopwords for baselines
├── word2vec_model         # train your word2vec model and put it here
├── ConFit         # ConFit model
├── machine_learning.py # machine laearning methods
├── JRMPM.py            # JRMPM model
├── IPJF.py             # IPJF model
├── LinkSAGE.py           # LinkSAGE model
├── APJFNN.py              # APJFNN model
├── BPJFNN.py              # BPJFNN model
ablation/
├── noAttention.py       # the  model without attention module
├── noCoAttention.py #the  model without coattention module
├── noEntity.py # the  model without entity module （del entity branch)
├── noText.py # the  model without text module（del text branch)
├──noSimcse.py    # he  model without SimCSE module
├──noLSTM.py    # he  model without biLSTM module
Resume Job Matching Dataset @ Hugging face/ #code for hugging-face dataset
├── APJFMF_models       # save trained models  
├── ConFit_models       # save trained models  
├── APJFMF.py       # our model  
├── confit.py       # ConFit model
├── common.py   # ConFit model  file
├── data_process.py #genertate data.csv from raw data (dataset/Resume Job Matching Dataset @ Hugging face)
├── dataset.py   # generate train/val/test sets
├── simcse_train.py   # generate simcse.pt file 
assets/
├── model.jpg              # model figure
README.md                  # explanatory document
requirements.txt           # related Libraries & Dependencies
```



## Data Privacy

Due to the highly sensitive nature of personal resume information and the data confidentiality agreement signed between the researchers of this paper and the relevant enterprise, the data portion cannot be disclosed to the public. Nevertheless, this study will provide the format of the model's data input, allowing subsequent researchers to utilize their own acquired data to conduct research.

