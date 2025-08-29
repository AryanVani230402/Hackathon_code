#!/usr/bin/env python3
"""
Example usage script for the TCS GenAI Lab Code Documentation Generator
"""

from tcs_code_documentation_generator import TCSCodeDocumentationPipeline
import os

def example_with_sample_code():
    """Example using the pipeline with sample code"""

    # Sample code to document - a LangChain application
    sample_code = """
from langchain_openai import ChatOpenAI
import os
import httpx 
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class TCSGenAIClient:
    """Client for accessing TCS GenAI Lab models"""

    def __init__(self, api_key, base_url="https://genailab.tcs.in"):
        self.client = httpx.Client(verify=False)
        self.api_key = api_key
        self.base_url = base_url
        self.available_models = {
            'gpt-3.5': 'azure/genailab-maas-gpt-35-turbo',
            'gpt-4': 'azure/genailab-maas-gpt-40',
            'deepseek': 'azure_ai/genailab-maas-DeepSeek-V3-0324',
            'llama': 'azure_ai/genailab-maas-Llama-3.3-70B-Instrut'
        }

    def get_llm(self, model_name='deepseek'):
        """Initialize and return LLM instance"""
        full_model_name = self.available_models.get(model_name, model_name)
        return ChatOpenAI(
            base_url=self.base_url,
            model=full_model_name,
            api_key=self.api_key,
            http_client=self.client
        )

    def simple_chat(self, message, model_name='deepseek'):
        """Simple chat interface"""
        llm = self.get_llm(model_name)
        response = llm.invoke(message)
        return response.content

class DocumentAnalyzer:
    """Analyzes documents using TCS GenAI models"""

    def __init__(self, tcs_client):
        self.client = tcs_client
        self.llm = tcs_client.get_llm('gpt-4')  # Use GPT-4 for analysis

    def analyze_document(self, document_text):
        """Analyze a document and extract key insights"""
        system_msg = SystemMessage(content="You are an expert document analyst.")
        human_msg = HumanMessage(content=f"Analyze this document: {document_text}")

        response = self.llm.invoke([system_msg, human_msg])
        return response.content

    def summarize_text(self, text, max_length=200):
        """Summarize text to specified length"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a text summarization expert."),
            ("human", f"Summarize this text in {max_length} words: {{text}}")
        ])

        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"text": text})

def run_analysis_pipeline(api_key, document_path):
    """Complete document analysis pipeline"""
    # Initialize TCS GenAI client
    tcs_client = TCSGenAIClient(api_key)

    # Create analyzer
    analyzer = DocumentAnalyzer(tcs_client)

    # Read document
    with open(document_path, 'r') as f:
        document_content = f.read()

    # Analyze document
    analysis = analyzer.analyze_document(document_content)
    summary = analyzer.summarize_text(document_content)

    return {
        'analysis': analysis,
        'summary': summary,
        'word_count': len(document_content.split())
    }

if __name__ == "__main__":
    # Example usage
    api_key = "sk-sLdobA5j-EVTS7NPisBqOw"
    results = run_analysis_pipeline(api_key, "sample_document.txt")
    print(f"Analysis Results: {results}")
"""

    # Set your TCS GenAI Lab API key here
    api_key = "sk-sLdobA5j-EVTS7NPisBqOw"  # Your provided API key

    # Initialize pipeline with TCS GenAI Lab
    pipeline = TCSCodeDocumentationPipeline(
        api_key=api_key,
        model_name="deepseek-v3",  # Use DeepSeek V3 model
        base_url="https://genailab.tcs.in"
    )

    # List available models
    print("🔍 Available models in TCS GenAI Lab:")
    pipeline.list_available_models()
    print("\n" + "="*60)

    # Process the sample code
    print("🚀 Processing sample LangChain code with TCS GenAI Lab...")
    result = pipeline.process_code_content(
        sample_code, 
        output_pdf="sample_langchain_documentation.pdf",
        source_name="sample_langchain_code"
    )

    if result:
        print("\n" + "="*60)
        print("📊 ANALYSIS RESULTS")
        print("="*60)
        print(f"📚 Libraries found: {len(result['analysis']['imports'])}")
        print(f"🔧 Functions found: {len(result['analysis']['functions'])}")
        print(f"🏗️  Classes found: {len(result['analysis']['classes'])}")
        print(f"📄 PDF generated: {result['pdf_file']}")
        print(f"🤖 Model used: {result['model_used']}")

        print("\n📋 Summary Preview:")
        print(result['summary'][:300] + "..." if len(result['summary']) > 300 else result['summary'])

def test_different_models():
    """Test documentation generation with different TCS GenAI models"""
    api_key = "sk-sLdobA5j-EVTS7NPisBqOw"

    simple_code = """
import pandas as pd

def process_data(df):
    """Clean and process dataframe"""
    return df.dropna().reset_index(drop=True)

def main():
    data = pd.read_csv('data.csv')
    clean_data = process_data(data)
    print(f"Processed {len(clean_data)} records")

if __name__ == "__main__":
    main()
"""

    models_to_test = ['deepseek-v3', 'gpt-4-mini', 'gpt-3.5']

    for model in models_to_test:
        print(f"\n🧪 Testing with {model}...")
        try:
            pipeline = TCSCodeDocumentationPipeline(
                api_key=api_key,
                model_name=model
            )

            result = pipeline.process_code_content(
                simple_code,
                output_pdf=f"test_{model.replace('-', '_')}_documentation.pdf",
                source_name=f"test_{model}"
            )

            if result:
                print(f"✅ Success with {model}")
                print(f"📊 Generated {len(result['summary'])} character summary")

        except Exception as e:
            print(f"❌ Error with {model}: {e}")

if __name__ == "__main__":
    # Run main example
    example_with_sample_code()

    # Uncomment to test different models
    # test_different_models()
