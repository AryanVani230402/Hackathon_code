
import os
import ast
import argparse
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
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
        Analyze Python code and provide clear, comprehensive documentation in clean plain text format. 
        Do not use any markdown, HTML, or special formatting. Use only plain text with simple punctuation.""")

        human_prompt = f"""Please analyze the following Python code and provide a comprehensive summary:

CODE:
{code_content}

ANALYSIS DATA:
- Imports: {analysis_data['imports']}
- Functions: {[f['name'] for f in analysis_data['functions']]}
- Classes: {[c['name'] for c in analysis_data['classes']]}

Please provide in simple plain text format:

1. SUMMARY: What this code does in 2-3 sentences

2. LIBRARIES AND TOOLS: List each library and its purpose

3. ARCHITECTURE: How components connect and overall design

4. DESIGN PATTERNS: Notable patterns or principles used

Use simple text formatting with clear section headers. No markdown, no HTML, no special characters except basic punctuation."""

        human_message = HumanMessage(content=human_prompt)

        try:
            response = self.llm.invoke([system_message, human_message])
            return response.content
        except Exception as e:
            return f"Error generating documentation: {e}"

    def generate_detailed_analysis(self, code_content, analysis_data):
        """Generate detailed function and class documentation"""

        system_message = SystemMessage(content="""You are an expert code documentation specialist. 
        Provide detailed technical documentation in clean plain text only. No markdown, HTML, or special formatting.""")

        human_prompt = f"""Please provide detailed documentation for each function and class in this code:

CODE:
{code_content[:2000]}

For each function, provide:
- Purpose and functionality
- Parameters and their types
- Return value and type
- Any side effects

For each class, provide:
- Purpose and responsibility
- Key methods and their roles
- Relationships with other components

Use plain text only with clear section headers. No markdown formatting, no special characters except basic punctuation."""

        human_message = HumanMessage(content=human_prompt)

        try:
            response = self.llm.invoke([system_message, human_message])
            return response.content
        except Exception as e:
            return f"Error generating detailed analysis: {e}"

class ImprovedTextCleaner:
    """Advanced text cleaning for ReportLab PDF generation"""

    @staticmethod
    def clean_text(text):
        """Clean text for safe ReportLab usage"""
        if not text:
            return ""

        text = str(text)

        # Remove all HTML/XML tags completely
        text = re.sub(r'<[^>]+>', '', text)

        # Remove markdown-style formatting
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # **bold**
        text = re.sub(r'\*(.+?)\*', r'\1', text)        # *italic*
        text = re.sub(r'`(.+?)`', r'\1', text)            # `code`
        text = re.sub(r'#{1,6}\s*(.+)', r'\1', text)     # # headers

        # Remove HTML entities
        text = text.replace('&amp;', '&')
        text = text.replace('&lt;', '<')
        text = text.replace('&gt;', '>')
        text = text.replace('&quot;', '"')
        text = text.replace('&#39;', "'")
        text = text.replace('&nbsp;', ' ')

        # Clean up line breaks and spacing
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Normalize double line breaks
        text = re.sub(r'\n{3,}', '\n\n', text)     # Remove excessive line breaks
        text = re.sub(r'\s{2,}', ' ', text)          # Remove excessive spaces

        # Remove special characters that might cause issues
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)

        return text.strip()

    @staticmethod
    def format_for_paragraph(text, max_line_length=80):
        """Format text with proper line breaks for paragraphs"""
        clean_text = ImprovedTextCleaner.clean_text(text)

        # Split into paragraphs
        paragraphs = clean_text.split('\n\n')
        formatted_paragraphs = []

        for para in paragraphs:
            if para.strip():
                # Wrap long lines
                words = para.split()
                lines = []
                current_line = []
                current_length = 0

                for word in words:
                    if current_length + len(word) + 1 <= max_line_length:
                        current_line.append(word)
                        current_length += len(word) + 1
                    else:
                        if current_line:
                            lines.append(' '.join(current_line))
                        current_line = [word]
                        current_length = len(word)

                if current_line:
                    lines.append(' '.join(current_line))

                formatted_paragraphs.append(' '.join(lines))

        return '\n\n'.join(formatted_paragraphs)

class PDFDocumentGenerator:
    """Generates clean PDF documentation from analysis results"""

    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.cleaner = ImprovedTextCleaner()
        self._setup_custom_styles()

    def _setup_custom_styles(self):
        """Setup custom paragraph styles"""
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=20,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=colors.darkblue,
            fontName='Helvetica-Bold'
        ))

        self.styles.add(ParagraphStyle(
            name='CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=16,
            spaceAfter=15,
            spaceBefore=20,
            textColor=colors.darkblue,
            fontName='Helvetica-Bold'
        ))

        self.styles.add(ParagraphStyle(
            name='SectionHeading',
            parent=self.styles['Heading3'],
            fontSize=14,
            spaceAfter=10,
            spaceBefore=15,
            textColor=colors.darkgreen,
            fontName='Helvetica-Bold'
        ))

        self.styles.add(ParagraphStyle(
            name='CleanNormal',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=8,
            spaceBefore=4,
            alignment=TA_JUSTIFY,
            fontName='Helvetica'
        ))

        self.styles.add(ParagraphStyle(
            name='CodeStyle',
            parent=self.styles['Normal'],
            fontName='Courier',
            fontSize=9,
            leftIndent=20,
            rightIndent=20,
            spaceBefore=10,
            spaceAfter=10,
            backgroundColor=colors.lightgrey,
            borderColor=colors.grey,
            borderWidth=1,
            borderPadding=8
        ))

    def generate_pdf(self, filename, code_content, analysis_data, ai_summary, detailed_analysis, model_info=""):
        """Generate comprehensive PDF documentation with clean formatting"""
        doc = SimpleDocTemplate(filename, pagesize=letter, leftMargin=72, rightMargin=72, topMargin=72, bottomMargin=72)
        story = []

        try:
            # Title Section
            story.append(Paragraph("Code Documentation Report", self.styles['CustomTitle']))

            if model_info:
                model_text = f"Generated using: {self.cleaner.clean_text(model_info)}"
                story.append(Paragraph(model_text, self.styles['Normal']))

            story.append(Spacer(1, 30))

            # Executive Summary Section
            story.append(Paragraph("Executive Summary", self.styles['CustomHeading']))

            clean_summary = self.cleaner.format_for_paragraph(ai_summary)

            # Split summary into logical sections
            summary_sections = clean_summary.split('\n\n')
            for section in summary_sections:
                if section.strip():
                    story.append(Paragraph(section.strip(), self.styles['CleanNormal']))
                    story.append(Spacer(1, 6))

            story.append(Spacer(1, 20))

            # Code Structure Overview
            story.append(Paragraph("Code Structure Overview", self.styles['CustomHeading']))

            # Statistics Summary
            stats_text = f"""This code contains {len(analysis_data['imports'])} import statements, 
            {len(analysis_data['functions'])} functions, {len(analysis_data['classes'])} classes, 
            and {len(analysis_data['variables'])} variables."""
            story.append(Paragraph(stats_text, self.styles['CleanNormal']))
            story.append(Spacer(1, 15))

            # Imports Table
            if analysis_data['imports']:
                story.append(Paragraph("Libraries and Imports", self.styles['SectionHeading']))
                import_data = [['Library/Module', 'Type']]

                for imp in analysis_data['imports'][:15]:  # Limit to prevent overflow
                    clean_imp = self.cleaner.clean_text(str(imp))
                    import_type = "Standard Library" if '.' not in clean_imp else "External Package"
                    import_data.append([clean_imp, import_type])

                import_table = Table(import_data, colWidths=[3*inch, 2*inch])
                import_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ]))
                story.append(import_table)
                story.append(Spacer(1, 20))

            # Functions Table
            if analysis_data['functions']:
                story.append(Paragraph("Functions", self.styles['SectionHeading']))
                func_data = [['Function Name', 'Parameters', 'Line']]

                for func in analysis_data['functions']:
                    clean_name = self.cleaner.clean_text(func['name'])
                    params = ', '.join(func['args']) if func['args'] else 'None'
                    clean_params = self.cleaner.clean_text(params)
                    if len(clean_params) > 30:
                        clean_params = clean_params[:27] + "..."
                    func_data.append([clean_name, clean_params, str(func['lineno'])])

                func_table = Table(func_data, colWidths=[2*inch, 2.5*inch, 0.5*inch])
                func_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkgreen),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightgreen),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ]))
                story.append(func_table)
                story.append(Spacer(1, 20))

            # Classes Table
            if analysis_data['classes']:
                story.append(Paragraph("Classes", self.styles['SectionHeading']))
                class_data = [['Class Name', 'Methods', 'Line']]

                for cls in analysis_data['classes']:
                    clean_cls_name = self.cleaner.clean_text(cls['name'])
                    methods = ', '.join(cls['methods']) if cls['methods'] else 'None'
                    clean_methods = self.cleaner.clean_text(methods)
                    if len(clean_methods) > 30:
                        clean_methods = clean_methods[:27] + "..."
                    class_data.append([clean_cls_name, clean_methods, str(cls['lineno'])])

                class_table = Table(class_data, colWidths=[2*inch, 2.5*inch, 0.5*inch])
                class_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkorange),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightyellow),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ]))
                story.append(class_table)
                story.append(Spacer(1, 20))

            # Detailed Analysis Section
            story.append(Paragraph("Detailed Component Analysis", self.styles['CustomHeading']))

            clean_detailed = self.cleaner.format_for_paragraph(detailed_analysis)

            # Split detailed analysis into manageable sections
            analysis_sections = clean_detailed.split('\n\n')
            for section in analysis_sections:
                if section.strip() and len(section.strip()) > 10:
                    story.append(Paragraph(section.strip(), self.styles['CleanNormal']))
                    story.append(Spacer(1, 8))

            story.append(Spacer(1, 20))

            # Code Preview Section
            story.append(Paragraph("Code Preview", self.styles['CustomHeading']))

            code_lines = code_content.split('\n')[:40]  # Show first 40 lines
            code_preview = '\n'.join(code_lines)
            if len(code_lines) == 40:
                code_preview += "\n... (showing first 40 lines)"

            # Clean the code preview
            clean_code = self.cleaner.clean_text(code_preview)

            # Use Preformatted for better code display
            story.append(Preformatted(clean_code, self.styles['CodeStyle']))

            # Build PDF
            doc.build(story)
            return filename

        except Exception as e:
            print(f"Error generating PDF: {e}")
            # Create minimal fallback PDF
            story = [
                Paragraph("Code Documentation Report", self.styles['CustomTitle']),
                Spacer(1, 20),
                Paragraph("Documentation Generation Error", self.styles['CustomHeading']),
                Paragraph(f"An error occurred while generating detailed documentation: {str(e)}", self.styles['Normal']),
                Paragraph(f"However, code analysis was successful:", self.styles['Normal']),
                Paragraph(f"- Found {len(analysis_data.get('functions', []))} functions", self.styles['Normal']),
                Paragraph(f"- Found {len(analysis_data.get('classes', []))} classes", self.styles['Normal']),
                Paragraph(f"- Found {len(analysis_data.get('imports', []))} imports", self.styles['Normal'])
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

        print("📄 Creating clean PDF documentation...")

        # Step 4: Generate PDF
        if output_pdf is None:
            base_name = Path(source_name).stem if source_name != "input_code" else "code_documentation"
            output_pdf = f"{base_name}_clean_documentation.pdf"

        try:
            self.pdf_generator.generate_pdf(
                output_pdf, 
                code_content, 
                analysis_data, 
                ai_summary, 
                detailed_analysis,
                self.model_name
            )

            print(f"✅ Clean documentation generated successfully: {output_pdf}")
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
    parser = argparse.ArgumentParser(description='Generate clean PDF documentation for Python code using TCS GenAI Lab')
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
        print("\n" + "="*60)
        print("CLEAN DOCUMENTATION SUMMARY")
        print("="*60)
        clean_summary = result['summary'][:400] + "..." if len(result['summary']) > 400 else result['summary']
        print(clean_summary)
        print(f"\nModel used: {result['model_used']}")
        print(f"PDF generated: {result['pdf_file']}")
    else:
        print("❌ Failed to generate documentation")

if __name__ == "__main__":
    main()
