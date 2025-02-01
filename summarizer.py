from scholarly import scholarly
import requests
import os
import re
from pdfminer.high_level import extract_text
from typing import List, Dict
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AcademicCareerSummarizer:
    def __init__(self, author_name: str, ollama_model: str = "mistral", logger: logging.Logger = None):
        self.author_name = author_name
        self.papers: List[Dict] = []
        self.ollama_model = ollama_model
        self.ollama_url = "http://localhost:11434/api/generate"
        self.base_dir = os.path.join("papers", re.sub(r'\W+', '_', author_name))
        self.logger = logger or logging.getLogger(__name__)
        
    def sanitize_filename(self, title: str) -> str:
        """Remove invalid characters from paper titles for filenames"""
        return re.sub(r'[\\/*?:"<>|]', "_", title)[:150]  # Truncate long titles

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

                # Verify PDF content
                if b'%PDF' not in response.content[:4]:
                    self.logger.warning(f"Invalid PDF content for {paper['title']}")
                    continue

                with open(pdf_path, 'wb') as f:
                    f.write(response.content)
                
                paper['pdf_path'] = pdf_path
                self.logger.info(f"Downloaded {paper['title']}")
                time.sleep(1)  # Rate limiting
            except Exception as e:
                self.logger.error(f"Error downloading {paper['title']}: {e}")

    def extract_paper_content(self, pdf_path: str) -> str:
        """Extract structured content from PDF with error handling"""
        try:
            full_text = extract_text(pdf_path)
            # Extract key sections using simple heuristics
            sections = {
                'abstract': self.find_section(full_text, ['abstract']),
                'introduction': self.find_section(full_text, ['introduction']),
                'conclusion': self.find_section(full_text, ['conclusion', 'discussion']),
                'methods': self.find_section(full_text, ['method', ' methodology', 'experimental'])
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
                return text[idx:idx+2000]  # Get next 2000 characters
        return ""

    def ollama_generate(self, prompt: str) -> str:
        """Generate response with improved error handling"""
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.5,
                "num_predict": 4096,
                "top_p": 0.9
            }
        }

        try:
            response = requests.post(self.ollama_url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json()['response']
        except Exception as e:
            self.logger.error(f"API Error: {e}")
            return ""

    def generate_detailed_summary(self) -> str:
        """Generate comprehensive career analysis"""
        if not self.papers:
            return "No publications found."

        # Process papers and prepare context
        context = f"## Academic Career Analysis for {self.author_name}\n\n"
        context += "### Publication Overview:\n"
        
        for idx, paper in enumerate(sorted(self.papers, 
                                         key=lambda x: int(x['year']) if x['year'].isdigit() else 0), 1):
            context += f"{idx}. {paper['year']}: {paper['title']}\n"
            context += f"   - Venue: {paper['venue']}\n"
            context += f"   - Citations: {paper['citations']}\n"
            context += f"   - Abstract: {paper['summary'][:500]}...\n"
            
            if paper['pdf_path']:
                extracted = self.extract_paper_content(paper['pdf_path'])
                context += f"\n   Key Paper Content:\n{extracted[:2000]}\n\n"

        analysis_prompt = f"""You are a senior academic analyst. Create a detailed career summary with these sections:

1. **Research Evolution**: Analyze chronological development of research interests and methodology changes. Identify key turning points.

2. **Key Contributions**: 
   - List 3-5 most significant works with their impact
   - Technical innovations and novel methodologies
   - Field-specific importance and real-world applications

3. **Collaboration Patterns**:
   - Frequent collaborators and institutions
   - Cross-disciplinary partnerships
   - Geographic distribution of collaborators

4. **Impact Analysis**:
   - Citation trends compared to field benchmarks
   - High-impact publications (top 1% citations)
   - Influence on subsequent research

5. **Future Directions**:
   - Predict potential research directions based on recent work
   - Identify emerging methodologies or technologies
   - Suggest promising collaborations or funding opportunities

Format requirements:
- Use academic tone but avoid jargon
- Include specific examples from papers
- Highlight technical details where appropriate
- Cite paper years/titles when referencing specific works
- Maintain strict factual accuracy based on provided data

Paper Context:
{context}"""

        return self.ollama_generate(analysis_prompt)

    def save_career_report(self, filename: str = None):
        """Save report with auto-generated filename"""
        if not filename:
            filename = f"{self.author_name.replace(' ', '_')}_career_report.md"
        
        summary = self.generate_detailed_summary()
        os.makedirs('reports', exist_ok=True)
        with open(f'reports/{filename}', 'w', encoding='utf-8') as f:
            f.write(summary)
        self.logger.info(f"Report saved to reports/{filename}")

summarizer = AcademicCareerSummarizer("Tova Milo")
summarizer.fetch_publications(max_papers=20)
summarizer.download_papers()
summarizer.save_career_report()