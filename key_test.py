from langchain_openai import ChatOpenAI

import os

import httpx 

client = httpx.Client(verify=False)

llm = ChatOpenAI( base_url= "https://genailab.tcs.in",
                 
                 model= "azure_ai/genailab-maas-DeepSeek-V3-0324",
                 
                 api_key="sk-sLdobA5j-EVTS7NPisBqOw",
                 
                 http_client = client)

response = llm.invoke("hi")
print(response)


