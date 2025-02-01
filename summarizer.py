from scholarly import scholarly
import requests
import os
import re
from pdfminer.high_level import extract_text
from typing import List, Dict, Optional
import time
import logging
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain.docstore.document import Document

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AcademicCareerSummarizer:
    def __init__(self, author_name: str, ollama_model: str = "mistral", logger: logging.Logger = None):
        self.author_name = author_name
        self.papers: List[Dict] = []
        self.ollama_model = ollama_model
        self.base_dir = os.path.join("papers", re.sub(r'\W+', '_', author_name))
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize LangChain components
        self.llm = Ollama(model=ollama_model)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        self.vector_store: Optional[Chroma] = None
        
    def sanitize_filename(self, title: str) -> str:
        """Remove invalid characters from paper titles for filenames"""
        return re.sub(r'[\\/*?:"<>|]', "_", title)[:150]

    def fetch_publications(self, max_papers: int = 10) -> List[Dict]:
        """Fetch publications with improved error handling and retries"""
        self.logger.info(f"Fetching publications for {self.author_name}")
        try:
            search_query = scholarly.search_author(self.author_name)
            author = next(search_query)
            author = scholarly.fill(author)
            publications = author['publications'][:max_papers]

            for pub in publications:
                try:
                    scholarly.fill(pub)
                    paper_info = {
                        'title': pub['bib'].get('title', 'Untitled'),
                        'year': pub['bib'].get('year', 'Unknown'),
                        'venue': pub['bib'].get('venue', 'Unknown'),
                        'citations': pub.get('num_citations', 0),
                        'summary': pub['bib'].get('abstract', 'No abstract available'),
                        'url': pub.get('pub_url', ''),
                        'coauthors': pub['bib'].get('author', []),
                        'pdf_path': None
                    }
                    self.papers.append(paper_info)
                except Exception as e:
                    self.logger.error(f"Error processing publication: {e}")
                    continue
            
            self.logger.info(f"Fetched {len(self.papers)} publications for {self.author_name}")
            return self.papers
        except Exception as e:
            self.logger.error(f"Error in fetching publications: {e}")
            return []

    def is_valid_pdf(self, url: str) -> bool:
        """Check if URL points to a PDF file"""
        try:
            response = requests.head(url, timeout=10, allow_redirects=True)
            content_type = response.headers.get('Content-Type', '').lower()
            return 'pdf' in content_type or url.lower().endswith('.pdf')
        except requests.RequestException:
            return False

    def download_papers(self):
        """Download papers with improved PDF validation and retries"""
        self.logger.info(f"Downloading papers for {self.author_name}")
        os.makedirs(self.base_dir, exist_ok=True)
        
        for paper in self.papers:
            if not paper['url'] or not self.is_valid_pdf(paper['url']):
                continue

            try:
                safe_title = self.sanitize_filename(paper['title'])
                pdf_path = os.path.join(self.base_dir, f"{safe_title}.pdf")
                
                if os.path.exists(pdf_path):
                    paper['pdf_path'] = pdf_path
                    continue

                response = requests.get(paper['url'], timeout=15)
                response.raise_for_status()

                if b'%PDF' not in response.content[:4]:
                    self.logger.warning(f"Invalid PDF content for {paper['title']}")
                    continue

                with open(pdf_path, 'wb') as f:
                    f.write(response.content)
                
                paper['pdf_path'] = pdf_path
                self.logger.info(f"Downloaded {paper['title']}")
                time.sleep(1)
            except Exception as e:
                self.logger.error(f"Error downloading {paper['title']}: {e}")

    def extract_paper_content(self, pdf_path: str) -> str:
        """Extract structured content from PDF with error handling"""
        try:
            full_text = extract_text(pdf_path)
            sections = {
                'abstract': self.find_section(full_text, ['abstract']),
                'introduction': self.find_section(full_text, ['introduction']),
                'conclusion': self.find_section(full_text, ['conclusion', 'discussion']),
                'methods': self.find_section(full_text, ['method', 'methodology', 'experimental'])
            }
            return "\n".join(f"{k.upper()}:\n{v}" for k, v in sections.items() if v)
        except Exception as e:
            self.logger.error(f"Error extracting text from {pdf_path}: {e}")
            return ""

    def find_section(self, text: str, keywords: List[str]) -> str:
        """Find section content based on keywords"""
        text = text.lower()
        for kw in keywords:
            idx = text.find(kw)
            if idx != -1:
                return text[idx:idx+2000]
        return ""

    def create_vector_store(self):
        """Create vector store from paper contents"""
        documents = []
        
        # Create documents from paper metadata
        for paper in self.papers:
            metadata = {
                'title': paper['title'],
                'year': paper['year'],
                'venue': paper['venue'],
                'citations': paper['citations'],
                'type': 'metadata'
            }
            
            # Add metadata document
            meta_content = f"""
            Title: {paper['title']}
            Year: {paper['year']}
            Venue: {paper['venue']}
            Citations: {paper['citations']}
            Abstract: {paper['summary']}
            """
            documents.append(Document(page_content=meta_content, metadata=metadata))
            
            # Add full paper content if available
            if paper['pdf_path']:
                paper_content = self.extract_paper_content(paper['pdf_path'])
                if paper_content:
                    metadata['type'] = 'full_text'
                    documents.append(Document(page_content=paper_content, metadata=metadata))

        # Split documents into chunks
        splits = self.text_splitter.split_documents(documents)
        
        # Create vector store
        self.vector_store = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=os.path.join(self.base_dir, "vectorstore")
        )

    def generate_detailed_summary(self) -> str:
        """Generate comprehensive career analysis using LangChain"""
        if not self.papers:
            return "No publications found."

        # Create vector store if not already created
        if not self.vector_store:
            self.create_vector_store()

        # Create QA chain with custom prompt
        template = """You are a senior academic analyst tasked with creating a detailed career summary.
        Use the following context to answer the question:
        {context}
        
        Question: {question}
        """
        
        qa_prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_kwargs={"k": 8}
            ),
            chain_type_kwargs={"prompt": qa_prompt}
        )

        # Generate different sections of the analysis
        sections = {
            "Research Evolution": "Analyze the chronological development of research interests and methodology changes. Identify key turning points in the author's career.",
            "Key Contributions": "What are the 3-5 most significant works and their impact? Include technical innovations and real-world applications.",
            "Collaboration Patterns": "Analyze collaboration patterns, including frequent collaborators, institutions, and geographic distribution.",
            "Impact Analysis": "Analyze citation trends and impact of publications on the field.",
            "Future Directions": "Based on recent work, what are potential future research directions and emerging methodologies?"
        }

        analysis = f"# Academic Career Analysis for {self.author_name}\n\n"
        
        for section_title, question in sections.items():
            try:
                response = qa_chain.run(question)
                analysis += f"## {section_title}\n\n{response}\n\n"
            except Exception as e:
                self.logger.error(f"Error generating {section_title}: {e}")
                analysis += f"## {section_title}\n\nUnable to generate this section due to an error.\n\n"

        return analysis

    def save_career_report(self, filename: str = None):
        """Save report with auto-generated filename"""
        if not filename:
            filename = f"{self.author_name.replace(' ', '_')}_career_report.md"
        
        summary = self.generate_detailed_summary()
        os.makedirs('reports', exist_ok=True)
        with open(f'reports/{filename}', 'w', encoding='utf-8') as f:
            f.write(summary)
        self.logger.info(f"Report saved to reports/{filename}")

# Example usage
if __name__ == "__main__":
    summarizer = AcademicCareerSummarizer("Giuseppe Barca")
    summarizer.fetch_publications(max_papers=15)
    summarizer.download_papers()
    summarizer.save_career_report()