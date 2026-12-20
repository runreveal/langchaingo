// Package openai provides an interface to OpenAI's language models.
//
// # Token Limits
//
// For setting token limits with OpenAI models, use openai.WithMaxCompletionTokens()
// for clarity. The OpenAI API now uses max_completion_tokens as the field for
// limiting output tokens.
//
//	// Recommended for clarity:
//	llm.GenerateContent(ctx, messages,
//	    openai.WithMaxCompletionTokens(100),
//	)
//
//	// Also works (backward compatible):
//	llm.GenerateContent(ctx, messages,
//	    llms.WithMaxTokens(100),
//	)
//
// Both options set the same underlying field. By default, the implementation sends
// max_completion_tokens (modern field). For older OpenAI-compatible servers that
// only support max_tokens, use WithLegacyMaxTokensField():
//
//	llm.GenerateContent(ctx, messages,
//	    llms.WithMaxTokens(100),
//	    openai.WithLegacyMaxTokensField(), // Forces use of max_tokens field
//	)
//
// # Compatible Endpoints
//
// WithNoAuthentication explicitly disables API-key headers, even when the process
// has OPENAI_API_KEY set. It is intended for deliberately unauthenticated endpoints.
//
// Some gateways return signed or encrypted reasoning_details with tool calls.
// Read GenerationInfo[GenInfoReasoningDetails] as []json.RawMessage and replay it
// with WithToolCallReasoningDetails, keyed by the assistant message's first tool
// call ID. Keep the map conversation-scoped and do not rewrite opaque values.
package openai
