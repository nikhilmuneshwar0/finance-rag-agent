# 🏦 Finance RAG Agent

A Retrieval-Augmented Generation (RAG) agent for financial regulation queries, powered by AWS Bedrock (Claude 3.7 Sonnet), LangChain, and ChromaDB. This intelligent assistant can answer questions about FCA rules, PRA regulations, and provide live stock price information.

## ✨ Features

- **📚 RAG-based Financial Regulation Assistant**: Query financial documents (FCA, PRA regulations) stored in a vector database
- **🤖 Agentic AI with Tool Calling**: Claude 3.7 Sonnet with native tool calling capabilities
- **📈 Live Stock Prices**: Real-time stock price fetching using yfinance
- **🧮 Calculator Tool**: Built-in calculator for financial calculations
- **💬 Streamlit UI**: Interactive chat interface for seamless user experience
- **🔍 Vector Search**: ChromaDB for efficient semantic search across financial documents

## 🏗️ Architecture

```
┌─────────────────┐
│   Streamlit UI  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────┐
│   LangChain     │◄─────┤  AWS Bedrock     │
│   RAG Chain     │      │  Claude 3.7      │
└────────┬────────┘      └──────────────────┘
         │
         ├──────────► ChromaDB (Vector Store)
         │
         └──────────► Tools (Stock API, Calculator)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- AWS Account with Bedrock access (eu-west-2 region)
- AWS credentials configured

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/nikhilmuneshwar0/finance-rag-agent.git
   cd finance-rag-agent
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   
   Create a `.env` file in the root directory:
   ```env
   AWS_REGION=eu-west-2
   AWS_ACCESS_KEY_ID=your_access_key
   AWS_SECRET_ACCESS_KEY=your_secret_key
   ```

5. **Prepare your documents**
   
   Place your PDF documents (FCA rules, PRA regulations, etc.) in the `data/` directory.

6. **Ingest documents into vector database**
   ```bash
   python ingest.py
   ```

7. **Run the application**
   ```bash
   streamlit run app.py
   ```

## 📁 Project Structure

```
finance-rag-agent/
│
├── app.py                 # Main Streamlit application
├── ingest.py             # Document ingestion script
├── requirements.txt      # Python dependencies
├── .env                  # Environment variables (not tracked)
│
├── data/                 # PDF documents for ingestion
├── chroma_db/           # Vector database storage
├── aws/                 # AWS-related files
└── venv/                # Virtual environment (not tracked)
```

## 🔧 Configuration

### Models

- **Embedding Model**: `amazon.titan-embed-text-v2:0`
- **LLM**: `anthropic.claude-3-7-sonnet-20250219-v1:0`
- **Region**: `eu-west-2` (London)

### Vector Store Settings

- **Chunk Size**: 1000 characters
- **Chunk Overlap**: 200 characters
- **Retrieval**: Top 6 most relevant chunks

## 🛠️ Available Tools

### 1. Stock Price Tool
```python
get_stock_price(ticker: str) -> str
```
Fetches the latest stock price for a given ticker symbol.

**Example**: "What's the current price of AAPL?"

### 2. Calculator Tool
```python
calculator(expression: str) -> str
```
Evaluates mathematical expressions securely.

**Example**: "Calculate 1250 * 0.05"

## 💬 Usage Examples

1. **Financial Regulation Query**:
   - "What are the FCA requirements for client money handling?"
   
2. **Stock Price Lookup**:
   - "Get me the latest price for TSLA"
   
3. **Financial Calculations**:
   - "Calculate the interest: 10000 * 0.035 * 5"

4. **Combined Queries**:
   - "What are PRA capital requirements and what's HSBC's current stock price?"

## 📦 Dependencies

- `langchain==0.3.2` - Framework for LLM applications
- `langchain-community==0.3.1` - Community integrations
- `langchain-aws==0.2.1` - AWS Bedrock integration
- `chromadb==0.5.11` - Vector database
- `streamlit==1.38.0` - Web interface
- `pypdf==5.0.0` - PDF processing
- `boto3==1.35.24` - AWS SDK
- `yfinance==0.2.49` - Stock price data
- `python-dotenv==1.0.1` - Environment management

## 🔐 Security Notes

- Never commit `.env` file or AWS credentials
- The calculator tool uses restricted `eval()` for safety
- Ensure Bedrock access is properly configured with IAM policies

## 📈 Performance

- Batch embedding processing (10 documents at a time)
- Streaming responses for better UX
- ChromaDB for fast vector similarity search

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👤 Author

**Nikhil Muneshwar**
- GitHub: [@nikhilmuneshwar0](https://github.com/nikhilmuneshwar0)

## 🐛 Troubleshooting

### Common Issues

1. **Bedrock Access Denied**
   - Ensure you've submitted and received approval for Bedrock use case
   - Check IAM permissions for Bedrock access

2. **ChromaDB Errors**
   - Delete `chroma_db/` and re-run `ingest.py`

3. **Model Not Found**
   - Verify the model ID is available in your AWS region
   - Consider using fallback model: `anthropic.claude-3-sonnet-20240229-v1:0`

## 🚀 Future Enhancements

- [ ] Add support for more financial data sources
- [ ] Implement conversation memory
- [ ] Add document upload via UI
- [ ] Deploy on AWS (Lambda + API Gateway)
- [ ] Add evaluation metrics using RAGAS
- [ ] Support multiple languages

---

Built with ❤️ using AWS Bedrock, LangChain, and Streamlit
