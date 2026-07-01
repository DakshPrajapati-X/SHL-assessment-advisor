# Approach Document: SHL Assessment Recommender

## Project Overview
I built a conversational API that helps hiring managers select SHL assessments. Recruiters often don't know exactly what test they need when they start looking. Standard keyword search fails if you don't know the right vocabulary. This system solves that by letting users describe the role in plain English, asking clarifying questions when needed, and eventually recommending a targeted list of assessments.

## System Design
The application runs on a FastAPI backend. Since the API needs to be stateless, every request contains the full conversation history. When the server starts, it parses the provided SHL product catalog JSON and loads it into memory. For each user request, the system retrieves relevant assessments from the catalog, feeds them into an LLM along with the conversation history, and returns a structured JSON response containing the agent's reply and any recommendations.

## Retrieval and Recommendation Logic
I decided to use a hybrid retrieval approach. I used BM25 for keyword search because it handles exact term matching well, which is important for specific job titles or acronyms. For semantic understanding (like matching "problem solving" to "cognitive ability"), I used FAISS with local `all-MiniLM-L6-v2` embeddings. 

To combine the results, I implemented Reciprocal Rank Fusion (RRF). I chose this hybrid setup because relying only on vector search often misses exact keyword hits, and relying only on keywords misses the actual meaning of the user's request. 

## LLM Usage
I chose Gemini 2.5 Flash for the language model because it is fast and supports strict JSON output formatting. Instead of building a complex multi-agent system, I wrote a single, comprehensive system prompt. The prompt gives the model the retrieved catalog context and instructs it to either ask clarifying questions if the request is too vague, or output a list of recommendations if it has enough context. It also has strict instructions to refuse off-topic questions.

## Hallucination Prevention
To make sure the agent never recommends tests that don't exist, I built a hard validation layer in Python. When the LLM generates a recommendation, the application doesn't just blindly return the URL the model came up with. Instead, it takes the suggested name and attempts to match it against the in-memory catalog dictionary. It pulls the verified URL and test type directly from the source data. If the model hallucinates a product, the validation layer simply drops it from the final response. 

## Deployment
I containerized the application using Docker and deployed it to Render's free tier. One major issue with free hosting is the cold start timeout. To fix this, I set up the Dockerfile to download the HuggingFace embedding model and pre-build the FAISS and BM25 indexes during the Docker build phase. When the container actually boots, it only has to load the files from disk, which allows the `/health` endpoint to respond well within Render's two-minute limit.

## Testing and Validation
I wrote a suite of tests using Pytest and FastAPI's TestClient. I wrote tests to verify that vague queries result in clarifying questions and specific queries result in recommendations. I also tested the turn limit constraint. I specifically implemented the turn counter to only count user messages, ensuring that the conversation correctly cuts off after exactly 8 user exchanges.

## Design Decisions
I went with FastAPI because it's the standard for modern Python APIs and handles async requests well. I chose local BM25 and FAISS instead of a managed vector database like Pinecone because the catalog is small enough to fit in memory, which keeps the architecture simple and reduces network latency. I used Docker because it guarantees the environment behaves exactly the same locally and on Render. Finally, keeping the architecture stateless was a deliberate choice to make the API easier to test and scale without worrying about session management or database persistence. 

## Conclusion
The final system is a fast, reliable API that guides users to the right SHL assessments without hallucinating. By combining a straightforward hybrid retrieval pipeline with strict Python-level validation, the agent provides accurate recommendations while remaining simple to deploy and maintain.
