"""Inspect Tensor shapes and indexing using fixed probabilities on CPU."""
import argparse

import torch


def run_training_loop():
    """Practice repeated SGD on fixed examples, without on-policy sampling."""
    torch.set_printoptions(precision=6)
    batch_logits = torch.tensor([
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 2.0],
    ], requires_grad=True)
    target_indices = torch.tensor([[0], [1]])
    # Fixed teaching weights already have requires_grad=False: no detach needed.
    advantages = torch.tensor([[1.0], [1.0]])
    optimizer = torch.optim.SGD([batch_logits], lr=0.1)

    for step in range(11):
        log_probs = torch.log_softmax(batch_logits, dim=-1)
        chosen_log_probs = log_probs.gather(dim=-1, index=target_indices)
        loss = -(advantages * chosen_log_probs).mean()
        if step in [0, 1, 5, 10]:
            print(f'step={step} loss={loss.item():.6f}')
            print('chosen_probs =', chosen_log_probs.detach().exp().flatten())
        if step == 10:
            break  # Log after 10 updates; do not perform an eleventh update.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def run_detach_demo():
    """Compare identical forward values with different gradient paths."""
    for use_detach in [False, True]:
        # New leaf each time, so gradients from the two cases cannot accumulate.
        x = torch.tensor(2.0, requires_grad=True)
        coefficient = 3.0 * x
        used_coefficient = coefficient.detach() if use_detach else coefficient
        output = used_coefficient * x
        output.backward()
        print('case =', 'detached' if use_detach else 'connected')
        print('coefficient_value =', used_coefficient.item())
        print('coefficient_requires_grad =', used_coefficient.requires_grad)
        print('output_value =', output.item())
        print('x_grad =', x.grad)


def run_gradient_accumulation():
    """Recompute one loss three times to inspect accumulation at fixed logits."""
    torch.set_printoptions(precision=6)
    logits = torch.tensor([2.0, 1.0, 0.0], requires_grad=True)
    optimizer = torch.optim.SGD([logits], lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    print('logits_before =', logits)
    for pass_index in range(1, 3):
        # Fresh forward pass; same context, action 0 and fixed advantage +1.
        loss = -torch.log_softmax(logits, dim=-1)[0]
        loss.backward()
        print(f'grad_after_pass_{pass_index} =', logits.grad)

    optimizer.zero_grad(set_to_none=True)
    print('grad_after_zero_grad =', logits.grad)
    loss = -torch.log_softmax(logits, dim=-1)[0]
    loss.backward()
    print('grad_after_fresh_backward =', logits.grad)
    print('logits_after =', logits)
    # Deliberately no optimizer.step(): parameters remain unchanged.


def run_optimizer_step():
    """One explicit SGD step on the same two fixed teaching samples."""
    torch.set_printoptions(precision=6)
    batch_logits = torch.tensor([
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 2.0],
    ], requires_grad=True)
    target_indices = torch.tensor([[0], [1]])
    advantages = torch.tensor([[1.0], [1.0]])
    optimizer = torch.optim.SGD(
        [batch_logits], lr=0.1, momentum=0.0, weight_decay=0.0, maximize=False
    )

    optimizer.zero_grad(set_to_none=True)
    log_probs = torch.log_softmax(batch_logits, dim=-1)
    chosen_log_probs = log_probs.gather(dim=-1, index=target_indices)
    loss = -(advantages * chosen_log_probs).mean()
    print('logits_before_step =', batch_logits)
    print('probs_before_step =', torch.softmax(batch_logits, dim=-1))
    print('loss_before_step =', loss.item())

    loss.backward()
    print('loss_gradient =', batch_logits.grad)
    optimizer.step()

    # Metrics only: recompute with updated logits and the same actions/advantages.
    with torch.no_grad():
        updated_log_probs = torch.log_softmax(batch_logits, dim=-1)
        updated_chosen_log_probs = updated_log_probs.gather(dim=-1, index=target_indices)
        updated_loss = -(advantages * updated_chosen_log_probs).mean()
        print('logits_after_step =', batch_logits)
        print('probs_after_step =', torch.softmax(batch_logits, dim=-1))
        print('loss_after_step =', updated_loss.item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logprobs', action='store_true',
                        help='Also inspect log-softmax over candidate tokens')
    parser.add_argument('--gather', action='store_true',
                        help='Select one specified candidate log probability per context')
    parser.add_argument('--backward', action='store_true',
                        help='Build an advantage-weighted loss and compute gradients once')
    parser.add_argument('--step', action='store_true',
                        help='Run the separate one-step SGD demonstration')
    parser.add_argument('--accumulation', action='store_true',
                        help='Inspect repeated backward calls with and without zero_grad')
    parser.add_argument('--detach', action='store_true',
                        help='Compare forward values and gradients with a detached coefficient')
    parser.add_argument('--loop', action='store_true',
                        help='Run ten SGD updates on the same fixed teaching examples')
    args = parser.parse_args()
    if args.loop:
        run_training_loop()
        return
    if args.detach:
        run_detach_demo()
        return
    if args.accumulation:
        run_gradient_accumulation()
        return
    if args.step:
        run_optimizer_step()
        return
    # One context, three candidate next tokens: ['5', '6', '.'].
    single_probs = torch.tensor([0.6, 0.3, 0.1])
    # Two contexts, with the same ordering of the three candidates.
    batch_probs = torch.tensor([
        [0.6, 0.3, 0.1],
        [0.1, 0.2, 0.7],
    ])

    print('single_probs =', single_probs)
    print('single_shape =', single_probs.shape)
    print('batch_probs =', batch_probs)
    print('batch_shape =', batch_probs.shape)
    print('batch_probs[1, 2] =', batch_probs[1, 2])
    if args.logprobs or args.gather or args.backward:
        # Fixed toy logits, not outputs from a loaded language model.
        batch_logits = torch.tensor([
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0],
        ], requires_grad=args.backward)
        # Last dimension is the candidate-token dimension.
        log_probs = torch.log_softmax(batch_logits, dim=-1)
        print('batch_logits =', batch_logits)
        print('log_probs =', log_probs)
        print('log_probs_shape =', log_probs.shape)
        print('selected_logprob =', log_probs[1, 2])
        if args.gather or args.backward:
            # Pretend these actions were sampled: token '5', then token '6'.
            # Each row is a separate context, not a time step of one answer.
            target_indices = torch.tensor([[0], [1]])
            chosen_log_probs = log_probs.gather(dim=-1, index=target_indices)
            print('target_indices =', target_indices)
            print('chosen_log_probs =', chosen_log_probs)
            print('chosen_shape =', chosen_log_probs.shape)
            if args.backward:
                # Fixed advantages for the two specified actions, not learned rewards.
                advantages = torch.tensor([[1.0], [1.0]])
                loss = -(advantages * chosen_log_probs).mean()
                print('advantages =', advantages)
                print('loss_value =', loss.item())
                print('grad_before_backward =', batch_logits.grad)
                loss.backward()
                print('grad_after_backward =', batch_logits.grad)
                # No optimizer step here: backward computes gradients, not updates.


if __name__ == '__main__':
    main()
