
import os
import ast
import argparse
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle, ListStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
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
        Provide clear, well-structured documentation. Format your response with proper sections and use simple numbering.""")

        human_prompt = f"""Analyze this Python code and provide a well-structured summary:

CODE:
{code_content}

ANALYSIS:
- Imports: {analysis_data['imports']}
- Functions: {[f['name'] for f in analysis_data['functions']]}
- Classes: {[c['name'] for c in analysis_data['classes']]}

Provide your response in exactly this format with clear sections:

OVERVIEW
Write 2-3 sentences explaining what this code does.

LIBRARIES USED
For each library, write one line like:
- library_name: explanation of its purpose

ARCHITECTURE
Explain how the components connect in 2-3 sentences.

DESIGN PATTERNS
List any notable patterns or principles in 2-3 sentences."""

        human_message = HumanMessage(content=human_prompt)

        try:
            response = self.llm.invoke([system_message, human_message])
            return response.content
        except Exception as e:
            return f"Error generating documentation: {e}"

    def generate_detailed_analysis(self, code_content, analysis_data):
        """Generate detailed function and class documentation"""

        system_message = SystemMessage(content="""You are a technical documentation expert. 
        Provide detailed analysis with clear structure for each function.""")

        human_prompt = f"""Provide detailed documentation for this code:

CODE:
{code_content[:2000]}

Format your response clearly with sections for each function. For each function use this exact format:

FUNCTION: function_name
Purpose: Brief description
Parameters: List each parameter with type and description
Return: What it returns and type
Effects: Any side effects

Use this same clear format for any classes or global variables."""

        human_message = HumanMessage(content=human_prompt)

        try:
            response = self.llm.invoke([system_message, human_message])
            return response.content
        except Exception as e:
            return f"Error generating detailed analysis: {e}"

class SuperTextFormatter:
    """Advanced text formatting for highly readable PDF output"""

    @staticmethod
    def clean_and_structure_text(text):
        """Clean and properly structure text for optimal readability"""
        if not text:
            return ""

        text = str(text)

        # Remove all HTML/XML tags
        text = re.sub(r'<[^>]+>', '', text)

        # Remove HTML entities
        entities = {
            '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"',
            '&#39;': "'", '&nbsp;': ' ', '&hellip;': '...'
        }
        for entity, replacement in entities.items():
            text = text.replace(entity, replacement)

        # Clean up spacing
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)

        return text.strip()

    @staticmethod
    def parse_structured_content(text):
        """Parse AI-generated text into structured sections"""
        clean_text = SuperTextFormatter.clean_and_structure_text(text)

        sections = {}
        current_section = None
        current_content = []

        lines = clean_text.split('\n')

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if this is a section header
            if line.isupper() and len(line) < 50 and not line.endswith('.'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content)
                current_section = line
                current_content = []
            elif current_section:
                current_content.append(line)

        # Add the last section
        if current_section and current_content:
            sections[current_section] = '\n'.join(current_content)

        return sections

    @staticmethod
    def format_list_items(text):
        """Format text with bullet points or numbered lists"""
        lines = text.split('\n')
        formatted_lines = []

        for line in lines:
            line = line.strip()
            if line.startswith('- ') or line.startswith('• '):
                formatted_lines.append(line)
            elif re.match(r'^\d+\.', line):
                formatted_lines.append(line)
            elif line and not line.startswith('-') and len(formatted_lines) > 0 and formatted_lines[-1].startswith(('- ', '• ', '1.', '2.', '3.', '4.')):
                # This might be a continuation of the previous point
                formatted_lines[-1] += ' ' + line
            else:
                formatted_lines.append(line)

        return '\n'.join(formatted_lines)

class SuperCleanPDFGenerator:
    """Generates exceptionally clean and readable PDF documentation"""

    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.formatter = SuperTextFormatter()
        self._setup_enhanced_styles()

    def _setup_enhanced_styles(self):
        """Setup enhanced styles for maximum readability"""

        # Title style
        self.styles.add(ParagraphStyle(
            name='SuperTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=40,
            spaceBefore=20,
            alignment=TA_CENTER,
            textColor=colors.darkblue,
            fontName='Helvetica-Bold'
        ))

        # Main section headings
        self.styles.add(ParagraphStyle(
            name='MainHeading',
            parent=self.styles['Heading1'],
            fontSize=18,
            spaceAfter=20,
            spaceBefore=30,
            textColor=colors.darkblue,
            fontName='Helvetica-Bold',
            borderWidth=2,
            borderColor=colors.darkblue,
            borderPadding=8,
            backgroundColor=colors.lightblue
        ))

        # Sub-section headings
        self.styles.add(ParagraphStyle(
            name='SubHeading',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceAfter=12,
            spaceBefore=18,
            textColor=colors.darkgreen,
            fontName='Helvetica-Bold'
        ))

        # Function/Component headings
        self.styles.add(ParagraphStyle(
            name='ComponentHeading',
            parent=self.styles['Heading3'],
            fontSize=12,
            spaceAfter=8,
            spaceBefore=15,
            textColor=colors.darkorange,
            fontName='Helvetica-Bold',
            leftIndent=20
        ))

        # Body text with excellent readability
        self.styles.add(ParagraphStyle(
            name='ReadableBody',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=12,
            spaceBefore=6,
            alignment=TA_JUSTIFY,
            fontName='Helvetica',
            leading=16
        ))

        # List items
        self.styles.add(ParagraphStyle(
            name='ListItem',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=8,
            spaceBefore=4,
            leftIndent=20,
            bulletIndent=10,
            fontName='Helvetica'
        ))

        # Code style
        self.styles.add(ParagraphStyle(
            name='SuperCode',
            parent=self.styles['Normal'],
            fontName='Courier',
            fontSize=9,
            leftIndent=30,
            rightIndent=30,
            spaceBefore=15,
            spaceAfter=15,
            backgroundColor=colors.lightgrey,
            borderColor=colors.darkgrey,
            borderWidth=1,
            borderPadding=10,
            leading=12
        ))

    def _add_structured_content(self, story, title, content):
        """Add structured content with proper formatting"""
        if not content:
            return

        # Add section title
        story.append(Paragraph(title, self.styles['MainHeading']))
        story.append(Spacer(1, 10))

        # Parse content into sections
        sections = self.formatter.parse_structured_content(content)

        if sections:
            for section_name, section_content in sections.items():
                # Add subsection header
                story.append(Paragraph(section_name.title(), self.styles['SubHeading']))

                # Format the content
                formatted_content = self.formatter.format_list_items(section_content)
                lines = formatted_content.split('\n')

                for line in lines:
                    if line.strip():
                        if line.startswith(('- ', '• ')) or re.match(r'^\d+\.', line):
                            story.append(Paragraph(line, self.styles['ListItem']))
                        else:
                            story.append(Paragraph(line, self.styles['ReadableBody']))

                story.append(Spacer(1, 8))
        else:
            # Fallback: treat as regular paragraphs
            paragraphs = content.split('\n\n')
            for para in paragraphs:
                if para.strip():
                    formatted_para = self.formatter.format_list_items(para)
                    story.append(Paragraph(formatted_para, self.styles['ReadableBody']))
                    story.append(Spacer(1, 6))

        story.append(Spacer(1, 20))

    def generate_pdf(self, filename, code_content, analysis_data, ai_summary, detailed_analysis, model_info=""):
        """Generate super clean and readable PDF documentation"""

        doc = SimpleDocTemplate(
            filename, 
            pagesize=letter,
            leftMargin=72,
            rightMargin=72, 
            topMargin=72,
            bottomMargin=72
        )

        story = []

        try:
            # Title page
            story.append(Paragraph("Code Documentation Report", self.styles['SuperTitle']))
            story.append(Spacer(1, 20))

            if model_info:
                model_text = f"Generated using: {self.formatter.clean_and_structure_text(model_info)}"
                story.append(Paragraph(model_text, self.styles['Normal']))
                story.append(Spacer(1, 30))

            # Executive Summary with structured formatting
            self._add_structured_content(story, "Executive Summary", ai_summary)

            # Code Structure Overview
            story.append(Paragraph("Code Structure Overview", self.styles['MainHeading']))
            story.append(Spacer(1, 10))

            # Statistics
            stats_text = f"""This code analysis reveals:

• {len(analysis_data['imports'])} import statements
• {len(analysis_data['functions'])} functions defined  
• {len(analysis_data['classes'])} classes defined
• {len(analysis_data['variables'])} variables declared"""

            story.append(Paragraph("Code Statistics", self.styles['SubHeading']))
            lines = stats_text.strip().split('\n')
            for line in lines:
                if line.strip():
                    story.append(Paragraph(line.strip(), self.styles['ListItem']))
            story.append(Spacer(1, 20))

            # Imports table with better formatting
            if analysis_data['imports']:
                story.append(Paragraph("Libraries and Dependencies", self.styles['SubHeading']))

                import_data = [['Library/Module', 'Type', 'Usage']]
                for imp in analysis_data['imports'][:10]:
                    clean_imp = self.formatter.clean_and_structure_text(str(imp))
                    lib_type = "Standard Library" if imp in ['os', 'sys', 're', 'json', 'math'] else "External Package"
                    usage = "Core functionality" if lib_type == "Standard Library" else "Data processing"
                    import_data.append([clean_imp, lib_type, usage])

                import_table = Table(import_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
                import_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 11),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('TOPPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ]))
                story.append(import_table)
                story.append(Spacer(1, 25))

            # Functions table with enhanced layout
            if analysis_data['functions']:
                story.append(Paragraph("Function Definitions", self.styles['SubHeading']))

                func_data = [['Function Name', 'Parameters', 'Line Number']]
                for func in analysis_data['functions']:
                    clean_name = self.formatter.clean_and_structure_text(func['name'])
                    params = ', '.join(func['args']) if func['args'] else '(no parameters)'
                    clean_params = self.formatter.clean_and_structure_text(params)
                    if len(clean_params) > 35:
                        clean_params = clean_params[:32] + "..."
                    func_data.append([clean_name, clean_params, str(func['lineno'])])

                func_table = Table(func_data, colWidths=[2*inch, 2.5*inch, 0.5*inch])
                func_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkgreen),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 11),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('TOPPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightgreen),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ]))
                story.append(func_table)
                story.append(Spacer(1, 25))

            # Classes table if any
            if analysis_data['classes']:
                story.append(Paragraph("Class Definitions", self.styles['SubHeading']))

                class_data = [['Class Name', 'Methods', 'Line Number']]
                for cls in analysis_data['classes']:
                    clean_cls_name = self.formatter.clean_and_structure_text(cls['name'])
                    methods = ', '.join(cls['methods']) if cls['methods'] else '(no methods)'
                    clean_methods = self.formatter.clean_and_structure_text(methods)
                    if len(clean_methods) > 35:
                        clean_methods = clean_methods[:32] + "..."
                    class_data.append([clean_cls_name, clean_methods, str(cls['lineno'])])

                class_table = Table(class_data, colWidths=[2*inch, 2.5*inch, 0.5*inch])
                class_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkorange),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 11),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('TOPPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.peachpuff),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ]))
                story.append(class_table)
                story.append(Spacer(1, 25))

            # Detailed Analysis with structured formatting
            self._add_structured_content(story, "Detailed Component Analysis", detailed_analysis)

            # Code Preview Section
            story.append(Paragraph("Source Code Preview", self.styles['MainHeading']))
            story.append(Spacer(1, 10))

            code_lines = code_content.split('\n')[:45]
            code_preview = '\n'.join(code_lines)
            if len(code_lines) == 45:
                code_preview += "\n\n... (showing first 45 lines of code)"

            clean_code = self.formatter.clean_and_structure_text(code_preview)
            story.append(Preformatted(clean_code, self.styles['SuperCode']))

            # Build the PDF
            doc.build(story)
            return filename

        except Exception as e:
            print(f"Error generating super clean PDF: {e}")
            # Create minimal fallback
            story = [
                Paragraph("Code Documentation Report", self.styles['SuperTitle']),
                Spacer(1, 30),
                Paragraph("Documentation Generation Error", self.styles['MainHeading']),
                Paragraph(f"An error occurred: {str(e)}", self.styles['ReadableBody']),
                Paragraph("Basic analysis completed successfully:", self.styles['ReadableBody']),
                Paragraph(f"• {len(analysis_data.get('functions', []))} functions found", self.styles['ListItem']),
                Paragraph(f"• {len(analysis_data.get('classes', []))} classes found", self.styles['ListItem']),
                Paragraph(f"• {len(analysis_data.get('imports', []))} imports found", self.styles['ListItem'])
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

        full_model_name = self.AVAILABLE_MODELS.get(model_name, model_name)
        if full_model_name not in self.AVAILABLE_MODELS.values():
            print(f"Warning: Model {model_name} not in available models list")

        self.ai_generator = TCSGenAIDocumentationGenerator(api_key, full_model_name, base_url)
        self.pdf_generator = SuperCleanPDFGenerator()
        self.model_name = full_model_name

    def list_available_models(self):
        """List all available models"""
        print("Available Models:")
        for short_name, full_name in self.AVAILABLE_MODELS.items():
            print(f"  {short_name}: {full_name}")

    def process_code_file(self, input_file, output_pdf=None):
        """Process a Python file and generate documentation"""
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

        analysis_data = self.analyzer.analyze_code(code_content)
        if analysis_data is None:
            return None

        print(f"🤖 Generating AI-powered documentation using {self.model_name}...")

        ai_summary = self.ai_generator.generate_summary(code_content, analysis_data)
        detailed_analysis = self.ai_generator.generate_detailed_analysis(code_content, analysis_data)

        print("📄 Creating super clean, readable PDF documentation...")

        if output_pdf is None:
            base_name = Path(source_name).stem if source_name != "input_code" else "code_documentation"
            output_pdf = f"{base_name}_super_clean_documentation.pdf"

        try:
            self.pdf_generator.generate_pdf(
                output_pdf, 
                code_content, 
                analysis_data, 
                ai_summary, 
                detailed_analysis,
                self.model_name
            )

            print(f"✅ Super clean documentation generated: {output_pdf}")
            print(f"📊 Used model: {self.model_name}")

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
    parser = argparse.ArgumentParser(description='Generate super clean, readable PDF documentation using TCS GenAI Lab')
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

    pipeline = TCSCodeDocumentationPipeline(args.api_key, args.model, args.base_url)

    if args.list_models:
        pipeline.list_available_models()
        return

    result = pipeline.process_code_file(args.input_file, args.output)

    if result:
        print("\n" + "="*70)
        print("SUPER CLEAN DOCUMENTATION SUMMARY")
        print("="*70)
        clean_summary = result['summary'][:300] + "..." if len(result['summary']) > 300 else result['summary']
        print(clean_summary)
        print(f"\n📄 PDF: {result['pdf_file']}")
        print(f"🤖 Model: {result['model_used']}")
    else:
        print("❌ Failed to generate documentation")

if __name__ == "__main__":
    main()
