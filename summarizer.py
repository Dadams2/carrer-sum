from scholarly import scholarly
import requests
import os
from pdfminer.high_level import extract_text

class AcademicCareerSummarizer:
    def __init__(self, author_name: str, ollama_model: str = "llama3.1"):
        self.author_name = author_name
        self.papers = []
        self.ollama_model = ollama_model
        self.ollama_url = "http://localhost:11434/api/generate"

    def fetch_publications(self, max_papers: int = 5):
        search_query = scholarly.search_author(self.author_name)
        try:
            author = next(search_query)
            author = scholarly.fill(author)
            publications = author['publications']
            
            self.papers = []
            for pub in list(publications)[:max_papers]:
                try:
                    scholarly.fill(pub)

                    paper_info = {
                        'title': pub['bib'].get('title', 'Untitled'),
                        'year': pub['bib'].get('year', 'Unknown'),
                        'venue': pub['bib'].get('venue', 'Unknown'),
                        'citations': pub['num_citations'],
                        'summary': pub['bib'].get('abstract', 'No abstract available'),
                        'url': pub.get('pub_url', None)
                    }
                    print(f"Processing: {paper_info['title']}")
                    self.papers.append(paper_info)
                except Exception as e:
                    print(f"Error fetching paper details: {e}")
            
            return self.papers
        except StopIteration:
            print(f"No author found with the name {self.author_name}")
            return []

    def download_papers(self):
        os.makedirs(f"papers/{self.author_name}", exist_ok=True)
        for paper in self.papers:
            if paper['url']:
                try:
                    response = requests.get(paper['url'])
                    response.raise_for_status()
                    pdf_path = f"papers/{self.author_name}/{paper['title'].replace(' ', '_')}.pdf"
                    with open(pdf_path, 'wb') as f:
                        f.write(response.content)
                    paper['pdf_path'] = pdf_path
                except requests.RequestException as e:
                    print(f"Error downloading paper {paper['title']}: {e}")

    def ollama_generate(self, prompt: str) -> str:
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 1024
            }
        }

        try:
            response = requests.post(self.ollama_url, json=payload)
            response.raise_for_status()
            return response.json()['response']
        except requests.RequestException as e:
            print(f"Error communicating with Ollama: {e}")
            return "Unable to generate summary due to API error."

    def generate_detailed_summary(self) -> str:
        if not self.papers:
            return "No publications found."
        
        sorted_papers = sorted(self.papers, key=lambda x: int(x.get('year', 0)) if x.get('year', '0').isdigit() else 0)
        
        context = f"Career Summary for {self.author_name}\n\n"
        context += "Publication History:\n"
        for paper in sorted_papers:
            context += f"- {paper['year']}: {paper['title']} (Citations: {paper['citations']})\n"
        
        context += "\nDetailed Publication Abstracts:\n"
        for paper in sorted_papers[:10]:
            context += f"Year {paper['year']}: {paper['summary']}\n\n"
        
        for paper in sorted_papers:
            if 'pdf_path' in paper:
                text = extract_text(paper['pdf_path'])
                chunks = [text[i:i+2048] for i in range(0, len(text), 2048)]
                for chunk in chunks:
                    context += f"\n{chunk}\n"
        
        prompt = f"""You are an academic career analysis expert. Provide a comprehensive career summary based on the following publication context:

{context}

Create a narrative that highlights:
1. Research trajectory and evolution
2. Key research contributions and impact
3. Citation impact and significance
4. Scholarly influence and research trends
5. Major milestones in the academic career
6. Technical concepts and methodologies used
7. Future research directions and potential extensions

Format the summary in a professional, academic tone. Provide specific insights and contextual analysis.

Detailed Career Summary:"""

        return self.ollama_generate(prompt)

    def save_career_report(self, filename: str = 'career_report.txt'):
        summary = self.generate_detailed_summary()
        os.makedirs('reports', exist_ok=True)
        with open(f'reports/{filename}', 'w', encoding='utf-8') as f:
            f.write(summary)
        print(f"Career report saved to {filename}")
