#pragma once

// Grammar-constrained decoding for `response_format: json_schema`.
//
// JsonSchemaDecoder is an incremental, deterministic pushdown parser over
// the *bytes* of the generated text. It compiles the supported subset of
// JSON Schema into a schema tree, then tracks a stack of parser frames as
// tokens are accepted. Before each sampling step, mask_logits() sets the
// logit of every vocabulary token that cannot extend the current partial
// output toward a schema-conforming document to -inf, so the sampler can
// only pick tokens that keep the JSON valid.
//
// Supported schema subset (anything else degrades to a permissive
// approximation — the mask never rejects a document the schema accepts,
// it may accept some it rejects):
//   - type: object/array/string/number/integer/boolean/null (+ unions)
//   - properties / required / additionalProperties (bool or schema)
//   - items (single schema; tuple form is treated as "any")
//   - enum / const (strings are matched exactly through a byte trie;
//     non-string enum values constrain only the JSON type)
//   - $ref to local "#/definitions/..." or "#/$defs/..." pointers
//   - anyOf / oneOf / allOf: union of member types, permissive payloads
// Ignored (permissive): pattern, min*/max* length/items, propertyNames,
// patternProperties, if/then/else, not, external $ref, format.
//
// EOS is masked until the document is complete (stack empty), which forces
// the model to close the JSON instead of stopping mid-structure.

#include <memory>
#include <nlohmann/json.hpp>
#include <string>

#include "../tensor/tensor.h"
#include "../tokenizer/bpe.h"

namespace serius {
namespace infer {

class JsonSchemaDecoder
{
   public:
    /// Compile `schema` (the inner JSON Schema object) against `tokenizer`.
    /// Returns nullptr when the schema is unusable — callers should fall
    /// back to the unconstrained prompt-hint path.
    static std::unique_ptr<JsonSchemaDecoder> create(const nlohmann::json &schema, const BPETokenizer &tokenizer);

    /// True when this decoder actually constrains generation.
    bool active() const { return active_; }

    /// Set the logits of every token that cannot legally continue the
    /// generated JSON to -inf. `logits` last row is the next-token
    /// distribution; modified in place. No-op when inactive or when the
    /// parser state died unexpectedly (fail-open).
    void mask_logits(core::Tensor &logits);

    /// Advance the parser state with the decoded text of an accepted token.
    /// Must be called exactly once per emitted token, in order.
    void accept_text(const std::string &text);

    /// True when the output so far is already a complete JSON document
    /// (only trailing whitespace may follow).
    bool document_complete() const;

    ~JsonSchemaDecoder();

   private:
    struct Impl;
    explicit JsonSchemaDecoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    bool active_ = false;
};

}  // namespace infer
}  // namespace serius
