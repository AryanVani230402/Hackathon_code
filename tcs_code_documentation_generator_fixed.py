
import os
import ast
import argparse
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import json
import re
import httpx
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

class CodeAnalyzer:
    """Analyzes Python code to extract structure and dependencies"""

    def __init__(self):
        self.imports = []
        self.functions = []
        self.classes = []
        self.variables = []

    def analyze_code(self, code_content):
        """Parse code and extract key components"""
        try:
            tree = ast.parse(code_content)
            self._extract_components(tree)
        except SyntaxError as e:
            print(f"Syntax error in code: {e}")
            return None

        return {
            'imports': self.imports,
            'functions': self.functions,
            'classes': self.classes,
            'variables': self.variables
        }

    def _extract_components(self, node):
        """Recursively extract components from AST"""
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                for alias in child.names:
                    self.imports.append(alias.name)
            elif isinstance(child, ast.ImportFrom):
                module = child.module or ""
                for alias in child.names:
                    self.imports.append(f"{module}.{alias.name}")
            elif isinstance(child, ast.FunctionDef):
                self.functions.append({
                    'name': child.name,
                    'args': [arg.arg for arg in child.args.args],
                    'lineno': child.lineno
                })
            elif isinstance(child, ast.ClassDef):
                methods = [node.name for node in child.body if isinstance(node, ast.FunctionDef)]
                self.classes.append({
                    'name': child.name,
                    'methods': methods,
                    'lineno': child.lineno
                })
            elif isinstance(child, ast.Assign):
                for target in child.targets:
                    if isinstance(target, ast.Name):
                        self.variables.append(target.id)

class TCSGenAIDocumentationGenerator:
    """Uses TCS GenAI Lab platform to generate documentation"""

    def __init__(self, api_key, model_name="azure_ai/genailab-maas-DeepSeek-V3-0324", base_url="https://genailab.tcs.in"):
        self.client = httpx.Client(verify=False)
        self.llm = ChatOpenAI(
            base_url=base_url,
            model=model_name,
            api_key=api_key,
            http_client=self.client
        )
        self.model_name = model_name

    def generate_summary(self, code_content, analysis_data):
        """Generate a comprehensive summary of the code"""

        system_message = SystemMessage(content="""You are an expert code documentation specialist. 
        Analyze Python code and provide clear, comprehensive documentation in plain text format without markdown.""")

        human_prompt = f"""Please analyze the following Python code and provide a comprehensive summary:

CODE:
{code_content}

ANALYSIS DATA:
- Imports: {analysis_data['imports']}
- Functions: {[f['name'] for f in analysis_data['functions']]}
- Classes: {[c['name'] for c in analysis_data['classes']]}

Please provide in plain text format (no markdown):
1. A brief summary of what this code does (2-3 sentences)
2. List of main libraries/tools used and their purpose
3. How the components are connected and the overall architecture
4. Any notable patterns or design principles used

Format your response in clear sections without using markdown formatting."""

        human_message = HumanMessage(content=human_prompt)

        try:
            response = self.llm.invoke([system_message, human_message])
            return response.content
        except Exception as e:
            return f"Error generating documentation: {e}"

    def generate_detailed_analysis(self, code_content, analysis_data):
        """Generate detailed function and class documentation"""

        system_message = SystemMessage(content="""You are an expert code documentation specialist. 
        Provide detailed technical documentation for Python code components in plain text format only.""")

        human_prompt = f"""Please provide detailed documentation for each function and class in this code:

CODE:
{code_content[:2000]}  # Limit to avoid token limits

For each function, provide:
- Purpose and functionality
- Parameters and their types
- Return value and type
- Any side effects

For each class, provide:
- Purpose and responsibility
- Key methods and their roles
- Relationships with other components

Format in plain text only, no markdown formatting, no special characters except basic punctuation."""

        human_message = HumanMessage(content=human_prompt)

        try:
            response = self.llm.invoke([system_message, human_message])
            return response.content
        except Exception as e:
            return f"Error generating detailed analysis: {e}"

class TextSanitizer:
    """Sanitizes text for safe use with ReportLab"""

    @staticmethod
    def clean_for_reportlab(text):
        """Clean text to be safe for ReportLab Paragraph"""
        if not text:
            return ""

        # Remove or escape problematic characters
        text = str(text)

        # Remove markdown-style formatting that could cause issues
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # Remove **bold**
        text = re.sub(r'\*(.+?)\*', r'\1', text)        # Remove *italic*
        text = re.sub(r'`(.+?)`', r'\1', text)            # Remove `code`
        text = re.sub(r'#{1,6}\s*(.+)', r'\1', text)     # Remove # headers

        # Replace line breaks with <br/> for ReportLab
        text = text.replace('\n', '<br/>')

        # Remove any remaining HTML-like tags except <br/>
        text = re.sub(r'<(?!br/?>).*?>', '', text)

        # Escape special characters that might cause issues
        text = text.replace('&', '&amp;')
        text = text.replace('<', '&lt;').replace('>', '&gt;')
        text = text.replace('<br/>', '<br/>')  # Restore <br/> after escaping

        # Remove multiple consecutive <br/> tags
        text = re.sub(r'(<br/>){3,}', '<br/><br/>', text)

        return text

class PDFDocumentGenerator:
    """Generates PDF documentation from analysis results"""

    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.sanitizer = TextSanitizer()
        self._setup_custom_styles()

    def _setup_custom_styles(self):
        """Setup custom paragraph styles"""
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=colors.darkblue
        ))

        self.styles.add(ParagraphStyle(
            name='CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceAfter=12,
            spaceBefore=12,
            textColor=colors.darkblue
        ))

        self.styles.add(ParagraphStyle(
            name='SafeNormal',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=6,
            spaceBefore=6
        ))

    def generate_pdf(self, filename, code_content, analysis_data, ai_summary, detailed_analysis, model_info=""):
        """Generate comprehensive PDF documentation"""
        doc = SimpleDocTemplate(filename, pagesize=letter)
        story = []

        try:
            # Title
            story.append(Paragraph("Code Documentation Report", self.styles['CustomTitle']))
            if model_info:
                clean_model_info = self.sanitizer.clean_for_reportlab(f"Generated using {model_info}")
                story.append(Paragraph(clean_model_info, self.styles['Normal']))
            story.append(Spacer(1, 20))

            # Executive Summary
            story.append(Paragraph("Executive Summary", self.styles['CustomHeading']))
            clean_summary = self.sanitizer.clean_for_reportlab(ai_summary)
            story.append(Paragraph(clean_summary, self.styles['SafeNormal']))
            story.append(Spacer(1, 20))

            # Code Structure Overview
            story.append(Paragraph("Code Structure Overview", self.styles['CustomHeading']))

            # Imports Table
            if analysis_data['imports']:
                story.append(Paragraph("Libraries and Imports:", self.styles['Heading3']))
                import_data = [['Library/Module', 'Purpose']]
                for imp in analysis_data['imports'][:10]:  # Limit to first 10
                    clean_imp = self.sanitizer.clean_for_reportlab(str(imp))
                    import_data.append([clean_imp, "External dependency"])

                import_table = Table(import_data)
                import_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                ]))
                story.append(import_table)
                story.append(Spacer(1, 20))

            # Functions Table
            if analysis_data['functions']:
                story.append(Paragraph("Functions:", self.styles['Heading3']))
                func_data = [['Function Name', 'Parameters', 'Line Number']]
                for func in analysis_data['functions']:
                    clean_name = self.sanitizer.clean_for_reportlab(func['name'])
                    params = ', '.join(func['args']) if func['args'] else 'None'
                    clean_params = self.sanitizer.clean_for_reportlab(params)
                    func_data.append([clean_name, clean_params, str(func['lineno'])])

                func_table = Table(func_data)
                func_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                ]))
                story.append(func_table)
                story.append(Spacer(1, 20))

            # Classes Table
            if analysis_data['classes']:
                story.append(Paragraph("Classes:", self.styles['Heading3']))
                class_data = [['Class Name', 'Methods', 'Line Number']]
                for cls in analysis_data['classes']:
                    clean_cls_name = self.sanitizer.clean_for_reportlab(cls['name'])
                    methods = ', '.join(cls['methods']) if cls['methods'] else 'None'
                    clean_methods = self.sanitizer.clean_for_reportlab(methods)
                    class_data.append([clean_cls_name, clean_methods, str(cls['lineno'])])

                class_table = Table(class_data)
                class_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                ]))
                story.append(class_table)
                story.append(Spacer(1, 20))

            # Detailed Analysis - with safe text handling
            story.append(Paragraph("Detailed Component Analysis", self.styles['CustomHeading']))
            clean_detailed = self.sanitizer.clean_for_reportlab(detailed_analysis)

            # Split long text into chunks to avoid parsing issues
            max_chunk_size = 2000
            if len(clean_detailed) > max_chunk_size:
                chunks = [clean_detailed[i:i+max_chunk_size] for i in range(0, len(clean_detailed), max_chunk_size)]
                for chunk in chunks:
                    story.append(Paragraph(chunk, self.styles['SafeNormal']))
                    story.append(Spacer(1, 6))
            else:
                story.append(Paragraph(clean_detailed, self.styles['SafeNormal']))

            story.append(Spacer(1, 20))

            # Code Preview (first 50 lines)
            story.append(Paragraph("Code Preview", self.styles['CustomHeading']))
            code_lines = code_content.split('\n')[:50]
            code_preview = '\n'.join(code_lines)
            if len(code_lines) == 50:
                code_preview += "\n... (truncated)"

            # Clean code preview and use preformatted style
            clean_code = self.sanitizer.clean_for_reportlab(code_preview)
            code_style = ParagraphStyle(
                name='Code',
                parent=self.styles['Normal'],
                fontName='Courier',
                fontSize=8,
                leftIndent=20,
                backgroundColor=colors.lightgrey,
                borderColor=colors.black,
                borderWidth=1,
                borderPadding=10
            )
            story.append(Paragraph(clean_code, code_style))

            # Build PDF
            doc.build(story)
            return filename

        except Exception as e:
            print(f"Error generating PDF: {e}")
            # Create a simple fallback PDF
            story = [
                Paragraph("Code Documentation Report", self.styles['CustomTitle']),
                Spacer(1, 20),
                Paragraph("Error occurred during detailed formatting. Basic information:", self.styles['Heading2']),
                Paragraph(f"Code analyzed successfully with {len(analysis_data.get('functions', []))} functions and {len(analysis_data.get('classes', []))} classes.", self.styles['Normal'])
            ]
            doc.build(story)
            return filename

class TCSCodeDocumentationPipeline:
    """Main pipeline orchestrating the documentation generation process"""

    AVAILABLE_MODELS = {
        'gpt-3.5': 'azure/genailab-maas-gpt-35-turbo',
        'gpt-4': 'azure/genailab-maas-gpt-40',
        'gpt-4-mini': 'azure/genailab-maas-gpt-40-mini',
        'deepseek-r1': 'azure_ai/genailab-maas-DeepSeek-R1',
        'deepseek-v3': 'azure_ai/genailab-maas-DeepSeek-V3-0324',
        'llama-vision': 'azure_ai/genailab-maas-Llama-3.2-90B-Vision-Instruct',
        'llama-70b': 'azure_ai/genailab-maas-Llama-3.3-70B-Instrut'
    }

    def __init__(self, api_key, model_name="deepseek-v3", base_url="https://genailab.tcs.in"):
        self.analyzer = CodeAnalyzer()

        # Get full model name from available models
        full_model_name = self.AVAILABLE_MODELS.get(model_name, model_name)
        if full_model_name not in self.AVAILABLE_MODELS.values():
            print(f"Warning: Model {model_name} not in available models list")

        self.ai_generator = TCSGenAIDocumentationGenerator(api_key, full_model_name, base_url)
        self.pdf_generator = PDFDocumentGenerator()
        self.model_name = full_model_name

    def list_available_models(self):
        """List all available models"""
        print("Available Models:")
        for short_name, full_name in self.AVAILABLE_MODELS.items():
            print(f"  {short_name}: {full_name}")

    def process_code_file(self, input_file, output_pdf=None):
        """Process a Python file and generate documentation"""
        # Read code file
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                code_content = f.read()
        except Exception as e:
            print(f"Error reading file {input_file}: {e}")
            return None

        return self.process_code_content(code_content, output_pdf, input_file)

    def process_code_content(self, code_content, output_pdf=None, source_name="input_code"):
        """Process code content and generate documentation"""
        print("🔍 Analyzing code structure...")

        # Step 1: Analyze code structure
        analysis_data = self.analyzer.analyze_code(code_content)
        if analysis_data is None:
            return None

        print(f"🤖 Generating AI-powered documentation using {self.model_name}...")

        # Step 2: Generate AI summary
        ai_summary = self.ai_generator.generate_summary(code_content, analysis_data)

        # Step 3: Generate detailed analysis
        detailed_analysis = self.ai_generator.generate_detailed_analysis(code_content, analysis_data)

        print("📄 Creating PDF documentation...")

        # Step 4: Generate PDF
        if output_pdf is None:
            base_name = Path(source_name).stem if source_name != "input_code" else "code_documentation"
            output_pdf = f"{base_name}_documentation.pdf"

        try:
            self.pdf_generator.generate_pdf(
                output_pdf, 
                code_content, 
                analysis_data, 
                ai_summary, 
                detailed_analysis,
                self.model_name
            )

            print(f"✅ Documentation generated successfully: {output_pdf}")
            print(f"📊 Used model: {self.model_name}")

            # Return summary for display
            return {
                'analysis': analysis_data,
                'summary': ai_summary,
                'detailed': detailed_analysis,
                'pdf_file': output_pdf,
                'model_used': self.model_name
            }
        except Exception as e:
            print(f"Error generating PDF: {e}")
            return None

def main():
    """Main function to run the documentation generator"""
    parser = argparse.ArgumentParser(description='Generate PDF documentation for Python code using TCS GenAI Lab')
    parser.add_argument('input_file', help='Path to the Python file to document')
    parser.add_argument('--output', '-o', help='Output PDF filename')
    parser.add_argument('--api-key', required=True, help='TCS GenAI Lab API key')
    parser.add_argument('--model', '-m', default='deepseek-v3', 
                       help='Model to use (deepseek-v3, gpt-4, gpt-3.5, etc.)')
    parser.add_argument('--base-url', default='https://genailab.tcs.in', 
                       help='Base URL for TCS GenAI Lab')
    parser.add_argument('--list-models', action='store_true', 
                       help='List available models and exit')

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = TCSCodeDocumentationPipeline(args.api_key, args.model, args.base_url)

    if args.list_models:
        pipeline.list_available_models()
        return

    # Process file
    result = pipeline.process_code_file(args.input_file, args.output)

    if result:
        print("\n" + "="*50)
        print("DOCUMENTATION SUMMARY")
        print("="*50)
        print(result['summary'][:500] + "..." if len(result['summary']) > 500 else result['summary'])
        print(f"\nModel used: {result['model_used']}")
    else:
        print("❌ Failed to generate documentation")

if __name__ == "__main__":
    main()
