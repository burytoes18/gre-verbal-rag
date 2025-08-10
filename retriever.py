import numpy as np
import json
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class GRERetriever:
    def __init__(self, npz_path: str, metadata_path: str):
        try:
            self.embeddings = np.load(npz_path)["embeddings"]
        except Exception as e:
            raise ValueError(f"Could not load embeddings from {npz_path}: {e}")

        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict) and "chunks" in data:
                    self.metadata = data["chunks"]
                    self.total_chunks = data.get("total_chunks", len(self.metadata))
                elif isinstance(data, list):
                    self.metadata = data
                    self.total_chunks = len(data)
                else:
                    raise ValueError("Metadata file must be a list or dict with 'chunks' key.")
        except Exception as e:
            raise ValueError(f"Could not load metadata from {metadata_path}: {e}")

        if len(self.metadata) != len(self.embeddings):
            logger.warning(f"⚠️ Mismatch: {len(self.metadata)} metadata vs {len(self.embeddings)} embeddings")

        logger.info(f"✅ Loaded {self.total_chunks} chunks with shape {self.embeddings.shape}")

    def query(self, query_text: str, embedder, top_k: int = 5, min_similarity: float = 0.3, framework_filter: Optional[str] = None) -> List[Dict]:
        """Return top-k relevant chunks for a query using cosine similarity"""
        query_embedding = embedder.encode([query_text], convert_to_numpy=True)
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        results = []
        for i, sim_score in enumerate(similarities):
            if sim_score >= min_similarity:
                chunk = self.metadata[i].copy()
                chunk['similarity_score'] = float(sim_score)
                chunk['chunk_index'] = i
                chunk['source_file'] = chunk.get('source_file', 'unknown')
                results.append(chunk)

        if framework_filter:
            framework_filter = framework_filter.lower()
            results = [r for r in results if framework_filter in r.get('framework_type', '').lower()]

        results.sort(key=lambda x: (x.get('similarity_score', 0), x.get('quality_score', 0)), reverse=True)

        if not results:
            logger.warning(f"⚠️ No results above similarity threshold ({min_similarity})")

        top_results = results[:top_k]
        logger.info(f"🔍 Query: '{query_text[:60]}...' → top {len(top_results)} / {len(results)} chunks returned")

        return top_results

    def enhanced_tc_query(self, query_text: str, embedder, top_k: int = 8, tc_mode: bool = False) -> List[Dict]:
        """Enhanced retrieval with TC-specific boosting and FIXED diversity filtering"""
        tc_keywords = {
            'structure': ['pivot', 'contrast', 'cause', 'effect', 'however', 'but', 'although', 'so that'],
            'content': ['blank', 'fill', 'choice', 'complete', 'text completion', 'tc'],
            'strategies': ['block of 4', 'polarity', 'reversal', 'theme trap', 'time contrast'],
            'context_clues': ['isolation', 'loneliness', 'companion', 'seclusion', 'fatigue', 'rancor']
        }

        # Expand query with contextual terms
        expanded_query = query_text
        query_lower = query_text.lower()
        
        if any(kw in query_lower for kw in ['alone', 'companion', 'isolated']):
            expanded_query += " isolation seclusion loneliness social"
        if any(kw in query_lower for kw in ['however', 'but', 'although']):
            expanded_query += " contrast pivot opposite reversal"
        if any(kw in query_lower for kw in ['so that', 'because', 'therefore']):
            expanded_query += " cause effect purpose reason"

        query_embedding = embedder.encode([expanded_query], convert_to_numpy=True)
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        results = []
        for i, sim_score in enumerate(similarities):
            if sim_score < 0.2:
                continue

            chunk = self.metadata[i].copy()
            chunk['base_similarity'] = float(sim_score)

            # Apply boosting
            boost_score = 0.0
            chunk_text = chunk.get('text', '').lower()
            framework_type = chunk.get('framework_type', '').lower()

            if tc_mode:
                if any(fw in framework_type for fw in ['tc', 'text completion', 'block of 4']):
                    boost_score += 0.25
                elif framework_type in ['cause-effect', 'time contrast']:
                    boost_score += 0.20
                elif 'pivot' in chunk_text or 'polarity' in chunk_text:
                    boost_score += 0.15

            for category, keywords in tc_keywords.items():
                matches = sum(1 for kw in keywords if kw in chunk_text)
                if matches > 0:
                    boost_score += min(matches * 0.05, 0.15)

            quality_score = chunk.get('quality_score', 0.5)
            boost_score += (quality_score - 0.5) * 0.1

            chunk['boosted_score'] = sim_score + boost_score
            chunk['boost_applied'] = boost_score
            chunk['similarity_score'] = chunk['boosted_score']
            results.append(chunk)

        # Sort by boosted score
        results.sort(key=lambda x: x['boosted_score'], reverse=True)

        # FIXED diversity logic - avoid over-pruning
        final_results = []
        source_files_used = set()
        framework_types_used = set()
        
        # Always take top 2 results regardless of diversity
        for chunk in results[:2]:
            final_results.append(chunk)
            source_files_used.add(chunk.get('source_file', ''))
            framework_types_used.add(chunk.get('framework_type', ''))
        
        # Then apply diversity for remaining slots
        score_threshold = results[0]['boosted_score'] * 0.7 if results else 0
        
        for chunk in results[2:]:
            if len(final_results) >= top_k:
                break
                
            source_file = chunk.get('source_file', '')
            framework = chunk.get('framework_type', '')
            
            # Add if: good score OR diverse source/framework OR really high score
            if (chunk['boosted_score'] >= score_threshold or 
                source_file not in source_files_used or 
                framework not in framework_types_used or
                chunk['boosted_score'] >= results[0]['boosted_score'] * 0.9):
                
                final_results.append(chunk)
                source_files_used.add(source_file)
                framework_types_used.add(framework)

        logger.info(f"🎯 TC-Enhanced Query: '{query_text[:50]}...' → {len(final_results)} high-quality chunks")
        logger.info(f"📊 Frameworks used: {list(framework_types_used)}")

        return final_results[:top_k]

    def get_framework_stats(self) -> Dict:
        framework_counts = {}
        for chunk in self.metadata:
            ftype = chunk.get('framework_type', 'Unknown')
            framework_counts[ftype] = framework_counts.get(ftype, 0) + 1

        return {
            "total_chunks": self.total_chunks,
            "framework_distribution": framework_counts,
            "available_frameworks": list(framework_counts.keys())
        }
