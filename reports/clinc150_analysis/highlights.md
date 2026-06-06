# CLINC150 Syntax Highlights

## Bucket deltas

### length
- short: delta_accuracy=0.0077 (baseline=0.9474, syntax=0.9551, n=779)
- medium: delta_accuracy=0.0090 (baseline=0.9494, syntax=0.9584, n=3224)
- long: delta_accuracy=0.0121 (baseline=0.9376, syntax=0.9497, n=497)

### multi_clause
- single_clause: delta_accuracy=0.0096 (baseline=0.9472, syntax=0.9568, n=3540)
- multi_clause: delta_accuracy=0.0073 (baseline=0.9500, syntax=0.9573, n=960)

### dependency_heavy
- light: delta_accuracy=0.0054 (baseline=0.9529, syntax=0.9582, n=2800)
- heavy: delta_accuracy=0.0153 (baseline=0.9394, syntax=0.9547, n=1700)

## Top improved intents (F1)

- reminder: baseline_f1=0.6047 -> syntax_f1=0.8727 (delta=0.2681)
- todo_list: baseline_f1=0.7436 -> syntax_f1=0.9355 (delta=0.1919)
- transactions: baseline_f1=0.7869 -> syntax_f1=0.8772 (delta=0.0903)
- change_ai_name: baseline_f1=0.8788 -> syntax_f1=0.9677 (delta=0.0890)
- smart_home: baseline_f1=0.8364 -> syntax_f1=0.9180 (delta=0.0817)
- taxes: baseline_f1=0.9206 -> syntax_f1=1.0000 (delta=0.0794)
- weather: baseline_f1=0.9091 -> syntax_f1=0.9836 (delta=0.0745)
- w2: baseline_f1=0.9286 -> syntax_f1=1.0000 (delta=0.0714)
- calendar_update: baseline_f1=0.8966 -> syntax_f1=0.9677 (delta=0.0712)
- bill_balance: baseline_f1=0.8852 -> syntax_f1=0.9508 (delta=0.0656)

## Top degraded intents (F1)

- travel_notification: baseline_f1=0.9333 -> syntax_f1=0.8657 (delta=-0.0677)
- book_flight: baseline_f1=0.9655 -> syntax_f1=0.9091 (delta=-0.0564)
- greeting: baseline_f1=1.0000 -> syntax_f1=0.9524 (delta=-0.0476)
- change_user_name: baseline_f1=0.9831 -> syntax_f1=0.9355 (delta=-0.0476)
- income: baseline_f1=0.9667 -> syntax_f1=0.9206 (delta=-0.0460)
- no: baseline_f1=0.9831 -> syntax_f1=0.9375 (delta=-0.0456)
- play_music: baseline_f1=0.9091 -> syntax_f1=0.8679 (delta=-0.0412)
- travel_suggestion: baseline_f1=0.9492 -> syntax_f1=0.9091 (delta=-0.0401)
- order_status: baseline_f1=0.9492 -> syntax_f1=0.9123 (delta=-0.0369)
- current_location: baseline_f1=0.9524 -> syntax_f1=0.9180 (delta=-0.0343)

## Syntax helps examples

- text: what would the word for grass be in finland
  gold=translate, baseline_pred=definition, syntax_pred=translate
  token_count=9, depth=3, multi_clause=False

- text: how much money can i transfer today
  gold=transfer, baseline_pred=exchange_rate, syntax_pred=transfer
  token_count=7, depth=3, multi_clause=False

- text: are there any travel bulletins about haiti
  gold=travel_alert, baseline_pred=fun_fact, syntax_pred=travel_alert
  token_count=7, depth=3, multi_clause=False

- text: is it ok if i use some of my pto on may 24th to may 29th
  gold=pto_request, baseline_pred=calendar, syntax_pred=pto_request
  token_count=16, depth=6, multi_clause=True

- text: when did i last collect my salary
  gold=payday, baseline_pred=income, syntax_pred=payday
  token_count=7, depth=2, multi_clause=True

- text: when will my payment be deposited
  gold=payday, baseline_pred=bill_due, syntax_pred=payday
  token_count=6, depth=2, multi_clause=True

- text: what is the shipping time for my card
  gold=replacement_card_duration, baseline_pred=bill_due, syntax_pred=replacement_card_duration
  token_count=8, depth=4, multi_clause=False

- text: what is the shipping wait for my card
  gold=replacement_card_duration, baseline_pred=how_busy, syntax_pred=replacement_card_duration
  token_count=8, depth=3, multi_clause=False

- text: tell time for another city: dallas
  gold=time, baseline_pred=distance, syntax_pred=time
  token_count=7, depth=3, multi_clause=False

- text: change name for me
  gold=change_user_name, baseline_pred=change_ai_name, syntax_pred=change_user_name
  token_count=4, depth=2, multi_clause=False
