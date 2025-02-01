from scholarly import scholarly
import requests
import json
import click
import os
from pdfminer.high_level import extract_text
from summarizer import AcademicCareerSummarizer
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@click.command()
@click.option('--max_papers', default=20, help='Maximum number of papers to retrieve')
def main(max_papers):
    with open('names.txt', 'r', encoding='utf-8') as file:
        author_names = file.readlines()
    
    for author_name in author_names:
        author_name = author_name.strip()
        logger.info(f"Generating report for {author_name}")
        if not author_name:
            continue
        
        summarizer = AcademicCareerSummarizer(author_name, logger=logger)
        
        # Fetch publications
        summarizer.fetch_publications(max_papers)
        
        # Download papers
        summarizer.download_papers()
        
        # Generate career summary
        summary = summarizer.generate_detailed_summary()
        
        # Save the summary to a file
        filename = f"{author_name.replace(' ', '_')}_career_report.md"
        summarizer.save_career_report(filename)
        logger.info(f"Career report for {author_name} saved to {filename}")

if __name__ == "__main__":
    main()