"""Inspect text encoding and decoding on CPU; no model weights are loaded."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text', default='答案是5。', help='Text to encode and decode')
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct',
                        help='Tokenizer repository or local directory')
    parser.add_argument('--chat', action='store_true',
                        help='Show how the tokenizer formats a user message for chat')
    args = parser.parse_args()

    from transformers import AutoTokenizer

    # Load only the tokenizer, not AutoModel or model weights.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.chat:
        messages = [{'role': 'user', 'content': args.text}]
        formatted_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        print('messages =', messages)
        print('formatted_text:')
        print(formatted_text)
        # The template already supplies its control tokens.
        chat_token_ids = tokenizer.encode(formatted_text, add_special_tokens=False)
        special_token_ids = {
            token: tokenizer.convert_tokens_to_ids(token)
            for token in tokenizer.all_special_tokens if token in formatted_text
        }
        decoded_chat = tokenizer.decode(
            chat_token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        print('special_token_ids =', special_token_ids)
        print('chat_token_ids =', chat_token_ids)
        print('decoded_chat_equal =', decoded_chat == formatted_text)
        return

    # Start with plain text; chat formatting and special tokens come next.
    token_ids = tokenizer.encode(args.text, add_special_tokens=False)
    decoded_text = tokenizer.decode(
        token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )

    print('text =', repr(args.text))
    print('character_count =', len(args.text))
    print('token_ids =', token_ids)
    print('token_count =', len(token_ids))
    print('decoded_text =', repr(decoded_text))
    print('round_trip_equal =', decoded_text == args.text)


if __name__ == '__main__':
    main()
