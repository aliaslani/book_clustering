#!/usr/bin/env python3
"""
PDF Document Clustering Script

A professional Python script that clusters PDF files in a directory based on their content/subjects.
Uses advanced NLP techniques and machine learning algorithms for accurate clustering.

Author: Senior Python Developer
Dependencies: PyPDF2, scikit-learn, nltk, pandas, numpy
"""

import os
import sys
import logging
import argparse
import shutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

import PyPDF2
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pdf_clustering.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class PDFDocument:
    """Data class to represent a PDF document with its metadata and content."""
    filepath: Path
    filename: str
    content: str
    word_count: int
    cluster_id: Optional[int] = None


class PDFTextExtractor:
    """Handles PDF text extraction with error handling and optimization."""

    @staticmethod
    def extract_text_from_pdf(pdf_path: Path) -> str:
        """
        Extract text content from a PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text content as string
        """
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""

                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        text += page_text + "\n"
                    except Exception as e:
                        logger.warning(f"Error extracting page {page_num} from {pdf_path}: {e}")
                        continue

                return text.strip()

        except Exception as e:
            logger.error(f"Error reading PDF {pdf_path}: {e}")
            return ""


class TextPreprocessor:
    """Handles text preprocessing for better clustering results."""

    def __init__(self):
        """Initialize the text preprocessor with NLTK components."""
        self._download_nltk_resources()

        # Initialize components with fallbacks
        try:
            self.lemmatizer = WordNetLemmatizer()
        except:
            self.lemmatizer = None
            logger.warning("WordNet lemmatizer not available, skipping lemmatization")

        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            # Fallback to basic English stop words
            self.stop_words = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
                'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his',
                'himself', 'she', 'her', 'hers', 'herself', 'it', 'its', 'itself',
                'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
                'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
                'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
                'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and',
                'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at',
                'by', 'for', 'with', 'through', 'during', 'before', 'after',
                'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
                'under', 'again', 'further', 'then', 'once'
            }
            logger.warning("NLTK stopwords not available, using basic set")

        # Add common PDF artifacts to stop words
        self.stop_words.update([
            'page', 'figure', 'table', 'pdf', 'document', 'file',
            'chapter', 'section', 'reference', 'bibliography'
        ])

    def _download_nltk_resources(self) -> None:
        """Download required NLTK resources."""
        required_resources = [
            'punkt', 'punkt_tab', 'stopwords', 'wordnet',
            'averaged_perceptron_tagger', 'omw-1.4'
        ]
        for resource in required_resources:
            try:
                # Try to use the resource to see if it's available
                if resource == 'punkt_tab':
                    nltk.data.find('tokenizers/punkt_tab')
                elif resource == 'punkt':
                    nltk.data.find('tokenizers/punkt')
                elif resource == 'stopwords':
                    nltk.data.find('corpora/stopwords')
                elif resource == 'wordnet':
                    nltk.data.find('corpora/wordnet')
                elif resource == 'averaged_perceptron_tagger':
                    nltk.data.find('taggers/averaged_perceptron_tagger')
                elif resource == 'omw-1.4':
                    nltk.data.find('corpora/omw-1.4')
            except LookupError:
                try:
                    logger.info(f"Downloading NLTK resource: {resource}")
                    nltk.download(resource, quiet=True)
                except Exception as e:
                    logger.warning(f"Failed to download {resource}: {e}")
                    # Continue without this resource

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for clustering.

        Args:
            text: Raw text to preprocess

        Returns:
            Preprocessed text
        """
        if not text:
            return ""

        # Convert to lowercase
        text = text.lower()

        # Tokenize - handle both old and new NLTK versions
        try:
            tokens = word_tokenize(text)
        except LookupError:
            # Fallback to simple split if NLTK tokenization fails
            logger.warning("NLTK tokenization failed, using simple split")
            tokens = text.split()

        # Remove non-alphabetic tokens and stop words
        try:
            if self.lemmatizer:
                tokens = [
                    self.lemmatizer.lemmatize(token)
                    for token in tokens
                    if token.isalpha()
                    and token not in self.stop_words
                    and len(token) > 2
                ]
            else:
                tokens = [
                    token for token in tokens
                    if token.isalpha()
                    and token not in self.stop_words
                    and len(token) > 2
                ]
        except Exception as e:
            logger.warning(f"Token processing failed: {e}, using basic filtering")
            tokens = [
                token for token in tokens
                if token.isalpha()
                and token not in self.stop_words
                and len(token) > 2
            ]

        return " ".join(tokens)


class PDFClusterer:
    """Main class for clustering PDF documents."""

    def __init__(self, directory_path: str, n_clusters: Optional[int] = None,
                 min_word_count: int = 50, max_features: int = 5000):
        """
        Initialize the PDF clusterer.

        Args:
            directory_path: Path to directory containing PDF files
            n_clusters: Number of clusters (auto-determined if None)
            min_word_count: Minimum word count for a PDF to be included
            max_features: Maximum number of TF-IDF features
        """
        self.directory_path = Path(directory_path)
        self.n_clusters = n_clusters
        self.min_word_count = min_word_count
        self.max_features = max_features

        self.text_extractor = PDFTextExtractor()
        self.text_preprocessor = TextPreprocessor()
        self.documents: List[PDFDocument] = []
        self.tfidf_matrix = None
        self.cluster_model = None
        self.vectorizer = None

        # Validate directory
        if not self.directory_path.exists():
            raise ValueError(f"Directory does not exist: {directory_path}")

    def load_pdf_documents(self) -> None:
        """Load and process all PDF files from the directory."""
        logger.info(f"Loading PDF files from: {self.directory_path}")

        pdf_files = list(self.directory_path.glob("*.pdf"))
        if not pdf_files:
            raise ValueError(f"No PDF files found in {self.directory_path}")

        logger.info(f"Found {len(pdf_files)} PDF files")

        for pdf_path in pdf_files:
            logger.info(f"Processing: {pdf_path.name}")

            # Extract text
            raw_text = self.text_extractor.extract_text_from_pdf(pdf_path)

            if not raw_text:
                logger.warning(f"No text extracted from {pdf_path.name}")
                continue

            # Preprocess text
            processed_text = self.text_preprocessor.preprocess_text(raw_text)
            word_count = len(processed_text.split())

            if word_count < self.min_word_count:
                logger.warning(f"Skipping {pdf_path.name}: insufficient content ({word_count} words)")
                continue

            # Create document object
            document = PDFDocument(
                filepath=pdf_path,
                filename=pdf_path.name,
                content=processed_text,
                word_count=word_count
            )

            self.documents.append(document)

        logger.info(f"Successfully processed {len(self.documents)} PDF files")

    def vectorize_documents(self) -> None:
        """Convert documents to TF-IDF vectors."""
        logger.info("Vectorizing documents using TF-IDF")

        if not self.documents:
            raise ValueError("No documents loaded")

        # Extract text content
        texts = [doc.content for doc in self.documents]

        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),  # Include bigrams
            min_df=2,  # Ignore terms that appear in less than 2 documents
            max_df=0.8,  # Ignore terms that appear in more than 80% of documents
            sublinear_tf=True,  # Apply sublinear tf scaling
            norm='l2'  # L2 normalization
        )

        # Fit and transform
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

        logger.info(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")

    def determine_optimal_clusters(self, max_clusters: int = 10) -> int:
        """
        Determine optimal number of clusters using silhouette analysis.

        Args:
            max_clusters: Maximum number of clusters to test

        Returns:
            Optimal number of clusters
        """
        logger.info("Determining optimal number of clusters")

        n_docs = len(self.documents)
        max_clusters = min(max_clusters, n_docs - 1)

        if max_clusters < 2:
            return 2

        silhouette_scores = []
        cluster_range = range(2, max_clusters + 1)

        for n_clusters in cluster_range:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(self.tfidf_matrix)
            silhouette_avg = silhouette_score(self.tfidf_matrix, cluster_labels)
            silhouette_scores.append(silhouette_avg)
            logger.info(f"Clusters: {n_clusters}, Silhouette Score: {silhouette_avg:.4f}")

        # Find optimal number of clusters
        optimal_idx = np.argmax(silhouette_scores)
        optimal_clusters = list(cluster_range)[optimal_idx]

        logger.info(f"Optimal number of clusters: {optimal_clusters}")
        return optimal_clusters

    def perform_clustering(self) -> None:
        """Perform K-means clustering on the documents."""
        logger.info("Performing clustering")

        if self.tfidf_matrix is None:
            raise ValueError("Documents must be vectorized first")

        # Determine number of clusters if not provided
        if self.n_clusters is None:
            self.n_clusters = self.determine_optimal_clusters()

        # Perform clustering
        self.cluster_model = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10,
            max_iter=300
        )

        cluster_labels = self.cluster_model.fit_predict(self.tfidf_matrix)

        # Assign cluster IDs to documents
        for doc, cluster_id in zip(self.documents, cluster_labels):
            doc.cluster_id = int(cluster_id)

        logger.info("Clustering completed successfully")

    def analyze_clusters(self) -> Dict[int, Dict]:
        """
        Analyze clusters and extract key terms for each cluster.

        Returns:
            Dictionary containing cluster analysis
        """
        logger.info("Analyzing clusters")

        if not self.cluster_model or not self.vectorizer:
            raise ValueError("Clustering must be performed first")

        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()

        # Get cluster centers
        cluster_centers = self.cluster_model.cluster_centers_

        cluster_analysis = {}

        for cluster_id in range(self.n_clusters):
            # Get documents in this cluster
            cluster_docs = [doc for doc in self.documents if doc.cluster_id == cluster_id]

            # Get top terms for this cluster
            center = cluster_centers[cluster_id]
            top_indices = center.argsort()[-10:][::-1]  # Top 10 terms
            top_terms = [feature_names[i] for i in top_indices]
            top_scores = [center[i] for i in top_indices]

            cluster_analysis[cluster_id] = {
                'document_count': len(cluster_docs),
                'documents': [doc.filename for doc in cluster_docs],
                'top_terms': list(zip(top_terms, top_scores)),
                'avg_word_count': np.mean([doc.word_count for doc in cluster_docs])
            }

        return cluster_analysis

    def save_results(self, output_dir: str = "clustering_results") -> None:
        """
        Save clustering results and organize files.

        Args:
            output_dir: Directory to save results
        """
        logger.info(f"Saving results to: {output_dir}")

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Create cluster directories and copy files
        cluster_stats = defaultdict(list)

        for doc in self.documents:
            cluster_dir = output_path / f"cluster_{doc.cluster_id}"
            cluster_dir.mkdir(exist_ok=True)

            # Copy PDF file to cluster directory
            destination = cluster_dir / doc.filename
            if not destination.exists():
                shutil.copy2(doc.filepath, destination)

            cluster_stats[doc.cluster_id].append({
                'filename': doc.filename,
                'word_count': doc.word_count,
                'filepath': str(doc.filepath)
            })

        # Generate analysis report
        cluster_analysis = self.analyze_clusters()

        # Create summary report
        report_lines = [
            "PDF Document Clustering Report",
            "=" * 50,
            f"Total documents processed: {len(self.documents)}",
            f"Number of clusters: {self.n_clusters}",
            f"TF-IDF features: {self.tfidf_matrix.shape[1]}",
            "",
            "Cluster Analysis:",
            "-" * 20
        ]

        for cluster_id, analysis in cluster_analysis.items():
            report_lines.extend([
                f"\nCluster {cluster_id}:",
                f"  Documents: {analysis['document_count']}",
                f"  Average word count: {analysis['avg_word_count']:.0f}",
                f"  Top terms: {', '.join([term for term, _ in analysis['top_terms'][:5]])}",
                f"  Files: {', '.join(analysis['documents'])}"
            ])

        # Save report
        report_path = output_path / "clustering_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        # Save detailed results as CSV
        results_data = []
        for doc in self.documents:
            results_data.append({
                'filename': doc.filename,
                'cluster_id': doc.cluster_id,
                'word_count': doc.word_count,
                'filepath': str(doc.filepath)
            })

        df = pd.DataFrame(results_data)
        df.to_csv(output_path / "clustering_results.csv", index=False)

        logger.info("Results saved successfully")

    def visualize_clusters(self, output_dir: str = "clustering_results") -> None:
        """
        Create visualizations of the clustering results.

        Args:
            output_dir: Directory to save visualizations
        """
        logger.info("Creating visualizations")

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # PCA for visualization
        pca = PCA(n_components=2, random_state=42)
        tfidf_2d = pca.fit_transform(self.tfidf_matrix.toarray())

        # Create scatter plot
        plt.figure(figsize=(12, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))

        for cluster_id in range(self.n_clusters):
            cluster_mask = np.array([doc.cluster_id == cluster_id for doc in self.documents])
            plt.scatter(
                tfidf_2d[cluster_mask, 0],
                tfidf_2d[cluster_mask, 1],
                c=[colors[cluster_id]],
                label=f'Cluster {cluster_id}',
                alpha=0.7,
                s=100
            )

        plt.title('PDF Document Clusters (PCA Visualization)', fontsize=16)
        plt.xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path / "cluster_visualization.png", dpi=300, bbox_inches='tight')
        plt.close()

        # Cluster size distribution
        cluster_sizes = [len([d for d in self.documents if d.cluster_id == i])
                        for i in range(self.n_clusters)]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(self.n_clusters), cluster_sizes,
                      color=colors[:self.n_clusters], alpha=0.7)
        plt.title('Cluster Size Distribution', fontsize=16)
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Documents')
        plt.grid(True, alpha=0.3)

        # Add value labels on bars
        for bar, size in zip(bars, cluster_sizes):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(size), ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(output_path / "cluster_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()

        logger.info("Visualizations saved successfully")

    def run_full_pipeline(self, output_dir: str = "clustering_results") -> None:
        """
        Run the complete clustering pipeline.

        Args:
            output_dir: Directory to save results
        """
        logger.info("Starting PDF clustering pipeline")

        try:
            self.load_pdf_documents()
            self.vectorize_documents()
            self.perform_clustering()
            self.save_results(output_dir)
            self.visualize_clusters(output_dir)

            logger.info("Pipeline completed successfully!")
            logger.info(f"Results saved to: {output_dir}")

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise


def main():
    """Main function with CLI interface."""
    parser = argparse.ArgumentParser(
        description="Cluster PDF files based on their content/subjects",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pdf_clustering.py /path/to/pdfs
  python pdf_clustering.py /path/to/pdfs --clusters 5 --output results
  python pdf_clustering.py /path/to/pdfs --min-words 100 --max-features 10000
        """
    )

    parser.add_argument(
        "directory",
        help="Directory containing PDF files to cluster"
    )

    parser.add_argument(
        "--clusters", "-c",
        type=int,
        default=None,
        help="Number of clusters (auto-determined if not specified)"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="clustering_results",
        help="Output directory for results (default: clustering_results)"
    )

    parser.add_argument(
        "--min-words",
        type=int,
        default=50,
        help="Minimum word count for a PDF to be included (default: 50)"
    )

    parser.add_argument(
        "--max-features",
        type=int,
        default=5000,
        help="Maximum number of TF-IDF features (default: 5000)"
    )

    args = parser.parse_args()

    try:
        clusterer = PDFClusterer(
            directory_path=args.directory,
            n_clusters=args.clusters,
            min_word_count=args.min_words,
            max_features=args.max_features
        )

        clusterer.run_full_pipeline(args.output)

    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
