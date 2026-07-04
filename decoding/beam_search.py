import torch
import torch.nn.functional as F

def beam_search_decode(model, image, tokenizer, beam_size=5, max_len=32, device='cuda', eos_token_id=None, pad_token_id=0):
    model.eval()
    with torch.no_grad():
        memory = model(image.to(device))  # memory: (batch=1, src_len, d_model)
    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id
    bos_id = tokenizer.bos_token_id
    # Support batch size 1 only
    beams = [([bos_id], 0.0)]
    for _ in range(max_len):
        new_beams = []
        for tokens, score in beams:
            if tokens[-1] == eos_token_id:
                new_beams.append((tokens, score))
                continue
            input_ids = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)  # (1, t)
            tgt_mask = model.decoder.generate_square_subsequent_mask(input_ids.size(1), device)
            logits = model(None, tgt_tokens=input_ids, tgt_mask=tgt_mask, )  # may expect memory internally; adapt if needed
            next_logits = logits[0, -1, :]
            log_probs = F.log_softmax(next_logits, dim=-1)
            topk_logps, topk_ids = torch.topk(log_probs, beam_size)
            for k in range(beam_size):
                new_tokens = tokens + [int(topk_ids[k].item())]
                new_score = score + float(topk_logps[k].item())
                new_beams.append((new_tokens, new_score))
        beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]
        if all(b[0][-1] == eos_token_id for b in beams):
            break
    best = beams[0][0]
    # remove special tokens
    filtered = [tok for tok in best if tok not in (pad_token_id, bos_id, eos_token_id)]
    return tokenizer.decode(filtered)
