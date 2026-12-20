package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

func TestChatReasoningDetailsRoundTrip(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			detailsJSON := `[{"index":0,"id":"rs-1","type":"reasoning.encrypted","data":"opaque-data","future":{"keep":true}},` +
				`{"index":1,"type":"reasoning.text","text":"Use a tool","signature":"unchanged"}]`
			var wantDetails any
			if err := json.Unmarshal([]byte(detailsJSON), &wantDetails); err != nil {
				t.Fatal(err)
			}
			requests := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				requests++
				if requests == 1 {
					if !stream {
						w.Header().Set("Content-Type", "application/json")
						fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","reasoning_details":%s,`+
							`"tool_calls":[{"id":"call-1","type":"function","function":{"name":"Echo","arguments":"{}"}}]},`+
							`"finish_reason":"tool_calls"}]}`, detailsJSON)
						return
					}
					w.Header().Set("Content-Type", "text/event-stream")
					for _, delta := range []string{
						`{"reasoning_details":[{"index":0,"id":"rs-1","type":"reasoning.encrypted","data":"opaque-","future":{"keep":true}}]}`,
						`{"reasoning_details":[{"index":0,"data":"data"},{"index":1,"type":"reasoning.text","text":"Use a "}]}`,
						`{"reasoning_details":[{"index":1,"text":"tool","signature":"unchanged"}]}`,
						`{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"Echo","arguments":"{}"}}]}`,
					} {
						fmt.Fprintf(w, "data: {\"choices\":[{\"index\":0,\"delta\":%s}]}\n\n", delta)
					}
					fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n")
					return
				}
				messages := requestMessages(t, body)
				if len(messages) != 3 {
					t.Errorf("message count = %d, want 3", len(messages))
				} else if got := messages[1]["reasoning_details"]; !reflect.DeepEqual(wantDetails, got) {
					t.Errorf("replayed reasoning_details = %#v, want %#v", got, wantDetails)
				}
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`)
			}))
			defer server.Close()
			model := newChatLLM(t, server.URL)
			history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "Call Echo")}
			options := []llms.CallOption{echoTools}
			if stream {
				options = append(options, llms.WithStreamingFunc(func(context.Context, []byte) error { return nil }))
			}
			reply, err := model.GenerateContent(context.Background(), history, options...)
			if err != nil {
				t.Fatal(err)
			}
			details, ok := reply.Choices[0].GenerationInfo[GenInfoReasoningDetails].([]json.RawMessage)
			if !ok || len(details) != 2 {
				t.Fatalf("reasoning details = %#v, want two opaque blocks", reply.Choices[0].GenerationInfo[GenInfoReasoningDetails])
			}
			history = append(history, llms.MessageContent{
				Role: llms.ChatMessageTypeAI, Parts: []llms.ContentPart{reply.Choices[0].ToolCalls[0]},
			}, toolResult("call-1", "nonce"))
			_, err = model.GenerateContent(context.Background(), history, echoTools,
				WithToolCallReasoningDetails(map[string][]json.RawMessage{"call-1": details}))
			if err != nil {
				t.Fatal(err)
			}
			if requests != 2 {
				t.Errorf("requests = %d, want 2", requests)
			}
		})
	}
}
