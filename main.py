from scholarly import scholarly
import requests
import json

class AcademicCareerSummarizer:
    def __init__(self, author_name: str, ollama_model: str = "llama3.1"):
        """
        Initialize the summarizer with an author's name and Ollama model.
        
        :param author_name: Full name of the academic
        :param ollama_model: Ollama model to use for summarization
        """
        self.author_name = author_name
        self.papers = []
        self.ollama_model = ollama_model
        self.ollama_url = "http://localhost:11434/api/generate"

    def fetch_publications(self, max_papers: int = 5):
        """
        Fetch publications for the specified author.
        
        :param max_papers: Maximum number of papers to retrieve
        :return: List of paper dictionaries
        """
        search_query = scholarly.search_author(self.author_name)
        try:
            author = next(search_query)
            author = scholarly.fill(author)
            publications = author['publications']
            
            self.papers = []
            for pub in list(publications)[:max_papers]:
                try:
                    scholarly.fill(pub)
                    print(pub)
                    paper_info = {
                        'title': pub['bib'].get('title', 'Untitled'),
                        'year': pub['bib'].get('year', 'Unknown'),
                        'venue': pub['bib'].get('venue', 'Unknown'),
                        'citations': pub['num_citations'],
                        'summary': pub['bib'].get('abstract', 'No abstract available')
                    }
                    self.papers.append(paper_info)
                except Exception as e:
                    print(f"Error fetching paper details: {e}")
            
            return self.papers
        except StopIteration:
            print(f"No author found with the name {self.author_name}")
            return []

    def ollama_generate(self, prompt: str) -> str:
        """
        Generate text using local Ollama instance.
        
        :param prompt: Input prompt for text generation
        :return: Generated text
        """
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

    def generate_career_summary(self) -> str:
        """
        Generate a comprehensive career summary using Ollama.
        
        :return: Detailed career summary text
        """
        if not self.papers:
            return "No publications found."
        
        # Sort papers by year
        sorted_papers = sorted(self.papers, key=lambda x: int(x.get('year', 0)) if x.get('year', '0').isdigit() else 0)
        
        # Prepare context for Ollama
        context = f"Career Summary for {self.author_name}\n\n"
        context += "Publication History:\n"
        for paper in sorted_papers:
            context += f"- {paper['year']}: {paper['title']} (Citations: {paper['citations']})\n"
        
        context += "\nDetailed Publication Abstracts:\n"
        for paper in sorted_papers[:10]:  # Include first 10 paper abstracts
            context += f"Year {paper['year']}: {paper['summary']}\n\n"
        
        # Generate summary prompt
        prompt = f"""You are an academic career analysis expert. Provide a comprehensive career summary based on the following publication context:

{context}

Create a narrative that highlights:
1. Research trajectory and evolution
2. Key research contributions and impact
3. Citation impact and significance
4. Scholarly influence and research trends
5. Major milestones in the academic career

Format the summary in a professional, academic tone. Provide specific insights and contextual analysis.

Detailed Career Summary:"""

        # Generate summary using Ollama
        return self.ollama_generate(prompt)

    def save_career_report(self, filename: str = 'career_report.txt'):
        """
        Save the career summary to a text file.
        
        :param filename: Output filename
        """
        summary = self.generate_career_summary()
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(summary)
        print(f"Career report saved to {filename}")

def main():
    # Example usage
    author_name = "Tova Milo"  # Replace with desired academic
    summarizer = AcademicCareerSummarizer(author_name)
    
    # Fetch publications
    publications = summarizer.fetch_publications()
    
    # Generate and save career summary
    summarizer.save_career_report()

if __name__ == "__main__":
    main()