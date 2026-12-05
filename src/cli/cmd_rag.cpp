#include "cli/cmd_rag.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../hub/search_engine.h"
#include "cli/args_parser.h"
#include "rag/retriever.h"

namespace serius {
namespace cli {

namespace {

const char* kDefaultIndexPath = "serius_rag.index";

struct RagOptions {
    std::string index_path = kDefaultIndexPath;
    std::string embed_model;
    size_t chunk_size = 1200;
    size_t chunk_overlap = 150;
    int top_k = 5;
    float threshold = 0.5f;
    bool hybrid = true;
    size_t dim = 768;
};

ArgsParser make_parser(const std::string& sub)
{
    ArgsParser parser("serius rag " + sub, "RAG index management");
    parser.add_flag({"help", "h", "Show this help", false, ""});
    parser.add_flag({"index", "", "Index file path", true, kDefaultIndexPath});
    parser.add_flag(
        {"embed-model", "", "Embedding model (GGUF/safetensors) for real embeddings", true, ""});
    parser.add_flag({"chunk-size", "", "Chunk size in chars (~4 chars/token)", true, "1200"});
    parser.add_flag({"chunk-overlap", "", "Chunk overlap in chars", true, "150"});
    parser.add_flag({"top-k", "", "Number of results", true, "5"});
    parser.add_flag({"threshold", "", "Min vector similarity for candidates", true, "0.5"});
    parser.add_flag({"no-hybrid", "", "Disable BM25+vector hybrid search", false, ""});
    parser.add_flag({"dim", "", "Embedding dim for hash fallback", true, "768"});
    return parser;
}

/// ArgsParser stores flags inside positionals_ as "--name"/"value" pairs.
/// This extracts only the real positional arguments.
std::vector<std::string> real_positionals(const ArgsParser& parser)
{
    std::vector<std::string> out;
    const auto& items = parser.positionals();
    for (size_t i = 0; i < items.size(); ++i) {
        if (!items[i].empty() && items[i][0] == '-') {
            ++i;  // skip the flag's value slot (every flag pushes a value)
            continue;
        }
        out.push_back(items[i]);
    }
    return out;
}

/// Returns false when parsing failed or --help was given; `showed_help`
/// distinguishes the two so callers can pick the exit code.
bool parse_common(ArgsParser& parser, int argc, char** argv, RagOptions& opt, bool& showed_help)
{
    showed_help = false;
    if (!parser.parse(argc, argv)) {
        std::cerr << "Error: " << parser.error() << "\n";
        parser.print_help();
        return false;
    }
    if (parser.has("help")) {
        parser.print_help();
        showed_help = true;
        return false;
    }
    opt.index_path = parser.get("index", kDefaultIndexPath);
    opt.embed_model = parser.get("embed-model");
    opt.chunk_size = static_cast<size_t>(parser.get_int("chunk-size", 1200));
    opt.chunk_overlap = static_cast<size_t>(parser.get_int("chunk-overlap", 150));
    opt.top_k = parser.get_int("top-k", 5);
    opt.threshold = parser.get_float("threshold", 0.5f);
    opt.hybrid = !parser.has("no-hybrid");
    opt.dim = static_cast<size_t>(parser.get_int("dim", 768));
    return true;
}

/// Build a retriever from options. When an embedding model is provided and
/// loads successfully, its output dim is probed with a throwaway embed so
/// the retriever config matches the backend.
std::unique_ptr<rag::RAGRetriever> make_retriever(const RagOptions& opt,
                                                  std::unique_ptr<hub::EmbeddingManager>& embed_mgr)
{
    size_t dim = opt.dim;
    if (!opt.embed_model.empty()) {
        embed_mgr = std::make_unique<hub::EmbeddingManager>();
        embed_mgr->load_model(opt.embed_model);
        if (embed_mgr->is_model_loaded()) {
            auto probe = embed_mgr->compute_document_embedding("probe");
            if (!probe.empty()) {
                dim = probe.size();
            }
        } else {
            std::cerr << "[rag] warning: embed model not loaded, using hash embeddings\n";
            embed_mgr.reset();
        }
    }

    rag::RAGRetriever::Config cfg;
    cfg.embedding_dim = dim;
    cfg.top_k = opt.top_k;
    cfg.similarity_threshold = opt.threshold;
    cfg.chunk_size = opt.chunk_size;
    cfg.chunk_overlap = opt.chunk_overlap;
    cfg.use_hybrid = opt.hybrid;

    auto retriever = std::make_unique<rag::RAGRetriever>(cfg);
    if (embed_mgr) {
        retriever->set_embedders(embed_mgr->document_embed_fn(), embed_mgr->query_embed_fn());
        std::cout << "[rag] embedder: " << opt.embed_model << " (dim=" << dim << ")\n";
    } else {
        std::cout << "[rag] embedder: hash fallback (dim=" << dim << ") — no semantic signal\n";
    }
    return retriever;
}

bool file_exists(const std::string& path)
{
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

bool load_or_fail(const std::unique_ptr<rag::RAGRetriever>& retriever,
                  const RagOptions& opt)
{
    if (file_exists(opt.index_path) && retriever->load_index(opt.index_path)) {
        return true;
    }
    std::cerr << "Error: no readable index at " << opt.index_path
              << " (run `serius rag index` first)\n";
    return false;
}

std::string read_text_file(const std::string& path, bool& ok)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        ok = false;
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    ok = true;
    return ss.str();
}

int cmd_index(int argc, char** argv)
{
    ArgsParser parser = make_parser("index");
    parser.add_flag({"id", "", "Document id for --text input", true, ""});
    parser.add_flag({"text", "", "Inline text to index instead of files", true, ""});
    RagOptions opt;
    bool showed_help = false;
    if (!parse_common(parser, argc, argv, opt, showed_help)) {
        return showed_help ? 0 : 1;
    }

    std::unique_ptr<hub::EmbeddingManager> embed_mgr;
    auto retriever = make_retriever(opt, embed_mgr);

    if (file_exists(opt.index_path)) {
        if (!retriever->load_index(opt.index_path)) {
            std::cerr << "Error: failed to load index " << opt.index_path << "\n";
            return 1;
        }
        std::cout << "[rag] loaded " << retriever->document_ids().size() << " chunks from "
                  << opt.index_path << "\n";
    }

    size_t ingested = 0;
    const std::string inline_text = parser.get("text");
    if (!inline_text.empty()) {
        std::string id = parser.get("id");
        if (id.empty()) {
            id = "inline";
        }
        size_t n = retriever->ingest_document(id, inline_text, rag::json{{"source", "inline"}});
        std::cout << "[rag] '" << id << "': " << n << " chunk(s)\n";
        ingested += n;
    }

    for (const auto& path : real_positionals(parser)) {
        bool ok = false;
        std::string text = read_text_file(path, ok);
        if (!ok) {
            std::cerr << "Error: cannot read " << path << "\n";
            continue;
        }
        // Document id = filename without extension (stable across runs).
        std::string id = std::filesystem::path(path).stem().string();
        if (id.empty()) {
            id = path;
        }
        const rag::json meta = rag::json{{"source", path}};
        size_t n = retriever->ingest_document(id, text, meta);
        std::cout << "[rag] '" << id << "' (" << path << "): " << n << " chunk(s), " << text.size()
                  << " chars\n";
        ingested += n;
    }

    if (ingested == 0) {
        std::cerr << "Error: nothing to index. Pass file paths or --text.\n";
        return 1;
    }

    if (!retriever->save_index(opt.index_path)) {
        std::cerr << "Error: failed to save index to " << opt.index_path << "\n";
        return 1;
    }
    std::cout << "[rag] saved " << retriever->document_ids().size() << " chunks -> " << opt.index_path
              << "\n";
    return 0;
}

int cmd_query(int argc, char** argv)
{
    ArgsParser parser = make_parser("query");
    parser.add_flag({"prompt", "", "Also print the full RAG prompt", false, ""});
    RagOptions opt;
    bool showed_help = false;
    if (!parse_common(parser, argc, argv, opt, showed_help)) {
        return showed_help ? 0 : 1;
    }

    // Join positional args: `serius rag query what is foo` works too.
    std::string query;
    for (const auto& p : real_positionals(parser)) {
        if (!query.empty()) {
            query += " ";
        }
        query += p;
    }
    if (query.empty()) {
        std::cerr << "Error: query text required, e.g. `serius rag query \"capital of France\"`\n";
        return 1;
    }

    std::unique_ptr<hub::EmbeddingManager> embed_mgr;
    auto retriever = make_retriever(opt, embed_mgr);
    if (!load_or_fail(retriever, opt)) {
        return 1;
    }

    auto results = retriever->query(query);
    if (results.empty()) {
        std::cout << "[rag] no results above threshold (try --threshold 0 or --no-hybrid)\n";
        return 0;
    }

    std::cout << "[rag] top-" << results.size() << " results for: " << query << "\n\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::cout << "[" << (i + 1) << "] " << r.id << "  score=" << r.score;
        if (r.metadata.contains("doc_id")) {
            std::cout << "  doc=" << r.metadata["doc_id"].get<std::string>()
                      << " chunk=" << r.metadata.value("chunk_index", 0);
        }
        std::cout << "\n" << r.text << "\n\n";
    }

    if (parser.has("prompt")) {
        std::cout << "----- RAG prompt -----\n";
        std::cout << retriever->retrieve(query) << "\n";
    }
    return 0;
}

int cmd_list(int argc, char** argv)
{
    ArgsParser parser = make_parser("list");
    RagOptions opt;
    bool showed_help = false;
    if (!parse_common(parser, argc, argv, opt, showed_help)) {
        return showed_help ? 0 : 1;
    }

    std::unique_ptr<hub::EmbeddingManager> embed_mgr;
    auto retriever = make_retriever(opt, embed_mgr);
    if (!load_or_fail(retriever, opt)) {
        return 1;
    }

    // Group chunk ids by document id (strip the #n suffix).
    std::map<std::string, int> docs;
    const auto ids = retriever->document_ids();
    for (const auto& cid : ids) {
        const size_t hash = cid.rfind('#');
        const std::string doc = (hash == std::string::npos) ? cid : cid.substr(0, hash);
        ++docs[doc];
    }
    std::cout << "[rag] " << docs.size() << " document(s), " << ids.size() << " chunk(s) in "
              << opt.index_path << "\n";
    for (const auto& kv : docs) {
        std::cout << "  " << kv.first << " (" << kv.second << " chunk(s))\n";
    }
    return 0;
}

int cmd_remove(int argc, char** argv)
{
    ArgsParser parser = make_parser("remove");
    RagOptions opt;
    bool showed_help = false;
    if (!parse_common(parser, argc, argv, opt, showed_help)) {
        return showed_help ? 0 : 1;
    }
    const auto pos = real_positionals(parser);
    if (pos.empty()) {
        std::cerr << "Error: document id required\n";
        return 1;
    }
    const std::string id = pos.front();

    std::unique_ptr<hub::EmbeddingManager> embed_mgr;
    auto retriever = make_retriever(opt, embed_mgr);
    if (!load_or_fail(retriever, opt)) {
        return 1;
    }
    const size_t before = retriever->document_ids().size();
    retriever->remove_document(id);
    const size_t after = retriever->document_ids().size();
    if (after == before) {
        std::cout << "[rag] no document '" << id << "' found\n";
        return 0;
    }
    if (!retriever->save_index(opt.index_path)) {
        std::cerr << "Error: failed to save index\n";
        return 1;
    }
    std::cout << "[rag] removed '" << id << "' (" << (before - after) << " chunk(s) dropped)\n";
    return 0;
}

int cmd_clear(int argc, char** argv)
{
    ArgsParser parser = make_parser("clear");
    RagOptions opt;
    bool showed_help = false;
    if (!parse_common(parser, argc, argv, opt, showed_help)) {
        return showed_help ? 0 : 1;
    }
    std::error_code ec;
    if (!std::filesystem::remove(opt.index_path, ec)) {
        std::cerr << "Error: cannot remove " << opt.index_path << ": " << ec.message() << "\n";
        return 1;
    }
    std::cout << "[rag] index " << opt.index_path << " deleted\n";
    return 0;
}

void print_help()
{
    std::cout << "Usage: serius rag <command> [OPTIONS]\n\n"
              << "Commands:\n"
              << "  index <file...> | --text \"...\"   Add documents to the index\n"
              << "  query \"<question>\"               Search the index\n"
              << "  list                               List indexed documents\n"
              << "  remove <id>                        Remove a document and its chunks\n"
              << "  clear                              Delete the index file\n\n"
              << "Common options:\n"
              << "  --index PATH        Index file (default " << kDefaultIndexPath << ")\n"
              << "  --embed-model PATH   Embedding GGUF/safetensors dir (real embeddings;\n"
              << "                      without it a hash fallback is used — tests only)\n"
              << "  --chunk-size N       Chunk size in chars (default 1200)\n"
              << "  --chunk-overlap N    Chunk overlap in chars (default 150)\n"
              << "  --top-k N            Results per query (default 5)\n"
              << "  --threshold F        Min vector similarity (default 0.5)\n"
              << "  --no-hybrid          Disable BM25+vector hybrid search\n"
              << "  --dim N              Hash embedding dim without embed model (default 768)\n";
}

}  // namespace

int cmd_rag(int argc, char** argv)
{
    if (argc < 2) {
        print_help();
        return 0;
    }
    const std::string sub = argv[1];

    if (sub == "index") return cmd_index(argc - 1, argv + 1);
    if (sub == "query") return cmd_query(argc - 1, argv + 1);
    if (sub == "list") return cmd_list(argc - 1, argv + 1);
    if (sub == "remove") return cmd_remove(argc - 1, argv + 1);
    if (sub == "clear") return cmd_clear(argc - 1, argv + 1);
    if (sub == "help" || sub == "--help" || sub == "-h") {
        print_help();
        return 0;
    }
    std::cerr << "Unknown rag subcommand: " << sub << "\n\n";
    print_help();
    return 1;
}

}  // namespace cli
}  // namespace serius
