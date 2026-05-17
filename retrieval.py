# retrieval.py
# retrieval tools for the application

from __future__ import annotations
import json
import logging
import math
import re
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass, asdict
from tqdm import tqdm


logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """ Represents a chunk of text from a document, along with metadata for retrieval """

    document_id: str # unique identifier for the document this chunk came from
    document_name: str # human-readable name of the document
    text: str # the actual text of the chunk
    chunk_index: int # the index of this chunk within the document (0-based)


class BM25Retriever:
    """ Implements a simple BM25 retrieval algorithm for ranking document chunks based on relevance to a query """

    def __init__(self, document_dirs, chunk_size = 300, overlap = 50, save_chunks = True):
        self.document_dirs = Path(document_dirs)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.k1 = 1.5 # BM25 parameter
        self.b = 0.75 # BM25 parameter
        self.save_chunks = save_chunks # whether to save the chunked documents to disk for inspection

        self.chunks = [] # list of DocumentChunk objects
        self._tf = [] # term frequencies for each chunk
        self._df = defaultdict(int) # document frequencies for each term
        self._document_lengths = [] # length of each chunk in terms of number of tokens
        self._avg_document_length = 0.0 # average chunk length across the corpus

        logger.info(f"Initializing BM25Retriever with document directory: {self.document_dirs} | chunk size: {self.chunk_size} | overlap: {self.overlap}, k1: {self.k1}, b: {self.b}")

        self._load_and_index()

    
    # loading and indexing function
    def _load_and_index(self) -> None:
        """ Loads all the markdown documents from the specified directory, splits them into chunks, and builds the BM25 index """

        markdown_files = sorted(self.document_dirs.glob("*.md"))

        if not markdown_files:
            logger.error(f"No markdown files found in directory: {self.document_dirs}")
            raise FileNotFoundError(f"No markdown files found in directory: {self.document_dirs}")
        
        logger.info(f"Found {len(markdown_files)} markdown files: {[f.name for f in markdown_files]}")

        for file in tqdm(markdown_files, desc = "Loading documents", unit = "doc"):
            document_id = file.stem
            text = file.read_text(encoding = "utf-8")
            word_count = len(text.split())

            logger.info(f"Reading '{file.name}' | words = {word_count}")

            document_chunks = list(self._chunk(text, file.name))

            logger.info(f"'{file.name}': {len(document_chunks)} chunks created")

            for i, chunk_text in enumerate(document_chunks):
                chunk = DocumentChunk(document_id = document_id, document_name = file.name, text = chunk_text, chunk_index = i)
                self.chunks.append(chunk)

                logger.debug(f"  Chunk {i} | doc = '{file.name}' | words = {len(chunk_text.split())}")
        
        logger.info(f"Total chunks across all documents: {len(self.chunks)}")
        self._build_index()

        # optionally save the chunks to disk for inspection
        if self.save_chunks:
            self._save_chunks()


    # chunking function
    def _chunk(self, text, doc_name = "") -> list:
        """ Splits the input text into chunks of approximately self.chunk_size tokens, with self.overlap tokens of overlap between chunks """

        words = text.split()
        if not words:
            logger.warning(f"Empty document passed to _chunk (doc = '{doc_name}')")
            return []
        
        chunks = []

        step = self.chunk_size - self.overlap
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + self.chunk_size])
            chunks.append(chunk)
        
        logger.debug(f"_chunk | doc = '{doc_name}' | total_words = {len(words)} | step = {step} | chunks_produced = {len(chunks)}")
        return chunks
    

    # tokenization function
    def _tokenize(self, text) -> list:
        """ Simple tokenization function that lowercases the text and strips punctuation """
        return re.findall(r"[a-z0-9]+", text.lower())
    

    # frequency counting and index building function
    def _build_index(self) -> None:
        """ Builds the BM25 index by calculating term frequencies, document frequencies, and average document length """
        logger.info(f"Building BM25 index over {len(self.chunks)} chunks...")

        for chunk in tqdm(self.chunks, desc = "Building BM25 index", unit = "chunk"):
            terms = self._tokenize(chunk.text)
            self._document_lengths.append(len(terms))

            term_freq = defaultdict(float)
            for term in terms:
                term_freq[term] += 1
            self._tf.append(dict(term_freq))

            for term in term_freq:
                self._df[term] += 1
            
        total = sum(self._document_lengths)
        self._avg_document_length = total / len(self._document_lengths) if self._document_lengths else 1.0

        logger.info(f"Index built | unique_terms = {len(self._df)} | avg_chunk_length = {self._avg_document_length:.1f} words")

    
    # utility function to save the chunks to disk for inspection
    def _save_chunks(self, path = "chunks.json") -> None:
        """ Saves the chunked documents to a JSON file for inspection """
        
        output = {
            "total_chunks": len(self.chunks),
            "total_documents": len(self.list_documents()),
            "avg_chunk_length_words": round(self._avg_document_length, 1),
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "chunks": [
                {
                    "document_id": chunk.document_id,
                    "document_name": chunk.document_name,
                    "chunk_index": chunk.chunk_index,
                    "word_count": len(chunk.text.split()),
                    "text": chunk.text,
                }
                for chunk in self.chunks
            ],
        }

        Path(path).write_text(json.dumps(output, indent = 4, ensure_ascii = False), encoding = "utf-8")
        logger.info(f"Chunks saved to '{path}' | "f"{len(self.chunks)} chunks from {len(self.list_documents())} documents")
        print(f"Chunks saved: {path}")

    
    # retrieval function
    def search(self, query, top_k = 5) -> list:
        """ Takes a query string and returns the top_k most relevant document chunks based on BM25 scores """
        logger.info(f"Search | query = '{query}' | top_k = {top_k}")

        query_terms = self._tokenize(query)
        N = len(self.chunks)
        scored = []

        for i, chunk in enumerate(self.chunks):
            score = 0.0
            document_length = self._document_lengths[i]
            for term in query_terms:
                term_freq = self._tf[i].get(term, 0.0)
                if term_freq == 0.0:
                    continue
                document_freq = self._df.get(term, 0)
                idf = math.log((N - document_freq + 0.5) / (document_freq + 0.5) + 1.0)
                normalized_tf = (term_freq * (self.k1 + 1.0)) / (term_freq + self.k1 * (1.0 - self.b + self.b * document_length / self._avg_document_length))
                score += idf * normalized_tf
            
            if score > 0.0:
                scored.append((score, i))
        
        scored.sort(reverse = True)

        results = []
        for score, index in scored[:top_k]:
            chunk = self.chunks[index]
            results.append({
                "document": chunk.document_id,
                "filename": chunk.document_name,
                "content": chunk.text,
                "score": round(score, 3)
            })

        logger.info(f"Search complete | query = '{query}' | results = {len(results)}")

        for result in results:
            logger.debug(f"'{result['document']}' | score = {result['score']} | preview = '{result['content'][:80].strip()}...'")
     
        return results
    

    # utility function to list all documents in the corpus
    def list_documents(self) -> list:
        """ Returns a list of all document names in the corpus """
        seen = {}
        for chunk in self.chunks:
            seen[chunk.document_id] = True
        docs = list(seen.keys())
        logger.debug(f"list_documents() : {docs}")
        return docs
    

    # utility function to get the full text of a document by its ID
    def get_document_text(self, document_id) -> str | None:
        """ Returns the full text of the document with the given ID """
        path = self.document_dirs / f"{document_id}.md"
        if path.exists():
            logger.info(f"get_document_text | found '{document_id}.md'")
            return path.read_text(encoding = "utf-8")
        logger.warning(f"get_document_text | document NOT found: '{document_id}'")
        return None
    

    # string representation function
    def __repr__(self) -> str:
        """ Returns a string representation of the retriever showing how many documents and chunks it has indexed """
        return f"BM25Retriever(docs = {len(self.list_documents())}, chunks = {len(self.chunks)})"