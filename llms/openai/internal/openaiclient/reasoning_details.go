package openaiclient

import (
	"encoding/json"
	"fmt"
)

// mergeReasoningDetails joins streamed string fragments by block index while
// keeping opaque fields intact. It never interprets signed or encrypted values.
func mergeReasoningDetails(current, deltas []json.RawMessage) ([]json.RawMessage, error) {
	for _, delta := range deltas {
		var incoming map[string]json.RawMessage
		if err := json.Unmarshal(delta, &incoming); err != nil {
			return nil, err
		}
		if incoming == nil {
			return nil, fmt.Errorf("reasoning detail must be an object")
		}
		match := -1
		for i, raw := range current {
			var existing map[string]json.RawMessage
			if err := json.Unmarshal(raw, &existing); err != nil {
				return nil, err
			}
			if index, ok := incoming["index"]; ok && string(index) == string(existing["index"]) {
				match = i
				break
			}
			if id, ok := incoming["id"]; ok && string(id) != "null" && string(id) == string(existing["id"]) {
				match = i
				break
			}
		}
		if match < 0 {
			current = append(current, append(json.RawMessage(nil), delta...))
			continue
		}
		var merged map[string]json.RawMessage
		if err := json.Unmarshal(current[match], &merged); err != nil {
			return nil, err
		}
		for key, value := range incoming {
			switch key {
			case "text", "summary", "data", "signature":
				var fragment, prefix string
				if json.Unmarshal(value, &fragment) == nil && json.Unmarshal(merged[key], &prefix) == nil {
					combined, err := json.Marshal(prefix + fragment)
					if err != nil {
						return nil, err
					}
					merged[key] = combined
					continue
				}
			}
			merged[key] = value
		}
		raw, err := json.Marshal(merged)
		if err != nil {
			return nil, err
		}
		current[match] = raw
	}
	return current, nil
}
