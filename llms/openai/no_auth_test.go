package openai

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

func TestNoAuthentication(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "environment-key-must-not-be-sent")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if value := r.Header.Get("Authorization"); value != "" {
			t.Error("unauthenticated client sent Authorization")
		}
		if value := r.Header.Get("api-key"); value != "" {
			t.Error("unauthenticated client sent api-key")
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	for _, options := range [][]Option{
		{WithNoAuthentication()},
		{WithToken("explicit-key"), WithNoAuthentication()},
		{WithNoAuthentication(), WithToken("explicit-key")},
	} {
		options = append(options, WithBaseURL(server.URL), WithModel("test-model"))
		model, err := New(options...)
		if err != nil {
			t.Fatal(err)
		}
		_, err = model.GenerateContent(context.Background(), []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}
