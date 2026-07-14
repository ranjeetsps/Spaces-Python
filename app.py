import gradio as gr
import numpy as np
import pandas as pd
#from scipy.spatial.distance import pdist
#from sklearn.metrics.pairwise import euclidean_distances

import asyncio
import base64
import json
from openai import OpenAI
import time

#exp =15
#client = OpenAI(api_key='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')
client = OpenAI(api_key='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')
ds1 = pd.read_csv("Jobs.csv")
ds2 = pd.read_csv("Candidates.csv")

jobTitle = list(ds1["Title"]) 
jobID = list(ds1["JobID"]) 
def getCandidateEmbed():
    iCount = 1
    i2=0
    while i2 < len(ds2):
        embed2 = get_embed2(ds2["Resume"][i2])
        candEmbed.append(embed2.reshape(1536,1))
        iCount =  iCount + 1    
        i2 = i2+1

def get_embed2(text_embed):
    response = client.embeddings.with_raw_response.create(
        model="text-embedding-ada-002",
        input=[text_embed],
        encoding_format="base64"
    )

    em_dict = response.http_response.json()
    em_ndarray = np.empty((len(em_dict["data"]), 1536), dtype=np.single)
    for i, item in enumerate(em_dict["data"]):
        em_bytes = base64.b64decode(item["embedding"])
        em_ndarray[i] = np.frombuffer(em_bytes, dtype=np.single)
        if not em_ndarray[i].size == 1536:
            raise ValueError
    em_meta = {
        **em_dict,
        "data": [{**item, "embedding": "..."} for item in em_dict["data"]],
    }
    return em_ndarray

def cosine_similarity(asingle, bsingle) -> np.double:
    """return normalized dot product of two arrays"""
    a = asingle.astype(np.double)
    b = bsingle.astype(np.double)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def getCandidate(exp,sk,jd,jt,top):
    #df2 = ds2.head(3)
    iCount = 1
    i2=0
    embed1 = get_embed2(jd+sk)
    while i2 < len(ds2):
        embed2 = candEmbed[i2]
        diff = cosine_similarity(embed1, embed2)
        ds2['Match'][i2] = diff
        iCount =  iCount + 1    
        i2 = i2+1

    df2 = ds2.query("Experience >= @exp")
    df2.reset_index(inplace = True, drop = True)
    
    df3 = df2.sort_values("Match",ascending=False)
    df4 = df3[['Title', 'Experience',"Match","Link"]]
    df4['Match'] = df4['Match'] * 100
    df4.rename(columns = {'Match':'Match %'}, inplace = True) 
    df5 = df4.head(int(len(df4)*(top/100)))
    return df5

def getCandidateNOAI(exp,sk,jd,jt,top):
    df2 = ds2.query("Experience >= @exp")
    df2.reset_index(inplace = True, drop = True)
    df5 = df2[['Title', 'Experience',"Match","Link"]]
    return df5

candEmbed = []
getCandidateEmbed()

with gr.Blocks() as demo:
    gr.Markdown(
    """
    # Candidate Search from Job Description and Skills using OpenAI
    """)
    #title = "Candidate Search POC Using Embeddings"
    jt = gr.Text(label="Job Title", placeholder="Please enter Job Title")
    jd =  gr.Text(label="Job Description", lines=5,placeholder="Please enter detailed Job Description for better match", info="This will affect match percentage")
    exp = gr.Slider(1, 25, value=0, step = 1, label="Experience", info="Resumes get filtered on this value")
    sk = gr.Text(label="Skills", placeholder="Please enter Skills", info="This will affect match percentage")
    #loc = gr.Text(label="Location")
    top = gr.Slider(1, 100, value=50, step = 1,label="Top Records(%) -- Please select the % of matching resumes you want to display",info="If no results are there try 100%")
    btn = gr.Button(value="Submit")
    dfCandidate = gr.DataFrame(
        datatype=["markdown", "markdown", "markdown", "markdown"],
    )
    
    btn.click(getCandidate,inputs=[exp,sk,jd,jt,top],outputs=[dfCandidate])
    demo.launch()