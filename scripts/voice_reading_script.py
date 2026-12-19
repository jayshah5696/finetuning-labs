"""Current reading script for a clean voice recording session.

Writes a session folder with the script to read and the exact text of each held-out
test sentence. The held-out lines are the eight prompts every voice system is scored on,
so your real recordings line up with generated clips in `voice_blind_eval.py make`.

    uv run --locked python scripts/voice_reading_script.py --out ~/voice-session
"""

import argparse
from pathlib import Path

# Never train on these. They are the evaluation prompts.
HELD_OUT = [
    (
        "casual",
        "I thought it would take all morning, but I had the first draft ready before lunch.",
    ),
    ("question", "Could you send me the latest version before the meeting?"),
    ("contrast", "I said Tuesday, not Thursday. That changes the whole plan."),
    (
        "numbers",
        "The next train leaves at seven fifteen, and the ticket costs twenty four dollars.",
    ),
    ("names", "Priya will meet Jordan near the library after work."),
    (
        "technical",
        "The server is healthy. The delay starts when the client opens a second connection.",
    ),
    ("list", "Bring a notebook, a charger, and something warm to wear."),
    (
        "long",
        (
            "When I sat down to write, I realized the explanation was clearer if I started with "
            "what happened yesterday and walked through the details in the order we found them."
        ),
    ),
]

ENROLLMENT = [
    "Read these three paragraphs in your normal speaking voice, as if explaining to a friend.",
    (
        "I spent most of last week trying to work out why my voice clone sounded a little off. "
        "The words were right and the pace was close, but there was something dull about it, "
        "like hearing myself through a wall. It turned out the problem was never the model. "
        "It was the microphone I had been using to record myself."
    ),
    (
        "So this time I am doing it properly. Quiet room, a decent mic, and a steady distance. "
        "I am reading at my normal speed, not slowing down for the computer, and I am letting "
        "my voice go up and down the way it does when I actually talk to someone."
    ),
    (
        "If this works, the next version should sound brighter and more like me. If it does not, "
        "at least we will know the recording is not the reason. Either way, it is a better test "
        "than guessing."
    ),
    "Then talk freely for one minute about anything: your week, a project, a trip.",
]

BLOCKS = [
    (
        "Everyday statements",
        [
            "I finished the first draft this morning.",
            "The coffee machine on the third floor is broken again.",
            "We should take the earlier train if we can.",
            "This keyboard is much quieter than the old one.",
            "I left the package with the doorman.",
            "The garden needs watering before the weekend.",
            "My back hurts from sitting all day.",
            "The new neighbors seem friendly enough.",
            "I forgot my umbrella at the office.",
            "Dinner is ready whenever you are.",
        ],
    ),
    (
        "Questions",
        [
            "What time does the store close tonight?",
            "Did you remember to charge the camera?",
            "Who is picking up the kids tomorrow?",
            "How long does the flight take from here?",
            "Can we reschedule the call to Friday?",
            "Where did you put the spare keys?",
            "Is the meeting still on for this afternoon?",
            "Why did the build fail this time?",
            "Do we need tickets in advance?",
            "Have you heard anything from the landlord?",
        ],
    ),
    (
        "Work and technology",
        [
            "The deploy went out at nine and nothing caught fire.",
            "Our latency budget is two hundred milliseconds at the ninety ninth percentile.",
            "Please review the pull request before the freeze on Friday.",
            "The database migration ran clean on staging.",
            "We are migrating the service to the new cluster next week.",
            "The bug only shows up when the cache is cold.",
            "I pushed a fix for the race condition in the scheduler.",
            "Backups run nightly and rotate after thirty days.",
            "The API returns an error if the token expires mid request.",
            "Logs are shipped to the warehouse every five minutes.",
        ],
    ),
    (
        "Numbers, dates, and times",
        [
            "The invoice totals one thousand two hundred and forty dollars.",
            "My appointment is on March fourteenth at eleven fifteen.",
            "Call me after six, but before half past eight.",
            "The project started in twenty nineteen and wrapped up last June.",
            "Roughly seventy percent of the traffic comes from mobile.",
            "The temperature dropped to minus five overnight.",
            "We ordered three pizzas, two salads, and one garlic bread.",
            "The train leaves at seven oh five and arrives at nine forty.",
            "That model has eighty two million parameters.",
            "The discount is fifteen percent until the end of the month.",
        ],
    ),
    (
        "Names and places",
        [
            "Send the contract to Priya and copy Marcus on the thread.",
            "The conference is in Lisbon this year, not Berlin.",
            "Dr. Okafor will see you at four.",
            "Yuki said the presentation went better than expected.",
            "We met at the cafe on Beaumont Street.",
            "The package is addressed to J. Shah at unit twelve.",
            "Ask Nadia about the design review notes.",
            "The client's name is Thierry, with a T H at the start.",
            "Our contact in São Paulo handles the logistics.",
            "Professor Lindqvist gave the opening talk.",
        ],
    ),
    (
        "Full-sentence commands",
        [
            "Please open the settings menu and select the voice option.",
            "Set a reminder for the dentist appointment next Tuesday.",
            "Turn the volume down a little, please.",
            "Add milk and eggs to the shopping list.",
            "Start the timer for twenty minutes.",
            "Send that message to the whole team.",
            "Play the first episode of the podcast.",
            "Dim the lights in the living room.",
            "Save this note to the projects folder.",
            "Cancel my subscription at the end of the billing period.",
        ],
    ),
    (
        "Short narrative",
        [
            "The dog waited by the door until the whole family came home.",
            "It started raining just as we reached the top of the hill.",
            "She read the letter twice before she answered it.",
            "The old clock in the hallway still keeps perfect time.",
            "We found the missing key under the plant pot.",
            "He painted the fence blue because it was the only color left.",
            "The cat slept through the entire thunderstorm.",
            "They walked home the long way to avoid the construction.",
            "The bread rose better this time than it did last week.",
            "By midnight, every box was packed and taped.",
        ],
    ),
    (
        "Reactions and exclamations",
        [
            "That is fantastic news, congratulations!",
            "Wait, how did that get in there?",
            "I cannot believe it actually worked.",
            "Ouch, that looks painful.",
            "What a mess this turned out to be.",
            "Well, that settles that.",
            "Finally! It has been stuck for hours.",
            "That is exactly what I was afraid of.",
            "Good grief, the traffic is awful today.",
            "Perfect, that is everything I needed.",
        ],
    ),
    (
        "Spoken lists",
        [
            "We need bread, butter, cheese, apples, and coffee.",
            "The plan is simple: audit, prepare, train, and evaluate.",
            "First the intro, then the demo, then questions.",
            "Colors on the chart are red, amber, green, and gray.",
            "The team is me, two engineers, and a designer.",
            "Pack the tent, the stove, two sleeping bags, and a lantern.",
            "Steps one through five are done; six and seven remain.",
            "Bring your laptop, charger, badge, and headphones.",
            "The menu has chicken, fish, or the vegetarian plate.",
            "It supports English, French, German, Spanish, and Italian.",
        ],
    ),
    (
        "Longer sentences",
        [
            "If the recordings pass the audit with at least thirty minutes of clean audio, we start the fine-tune this weekend.",
            "The reason the old profile sounded flat is that it was cloned from a sixteen kilohertz dictation clip with background noise.",
            "After the voicepack is extracted, we compare it against the stock voices and the Zonos profile in a blind listening test.",
            "The whole training run costs less than a nice dinner, but only if the dataset is clean enough that we do not repeat it.",
            "What surprised me most was how much difference the punctuation made to the rhythm of the synthesized speech.",
            "We should keep the original recordings untouched and work from copies, in case the first fine-tune goes sideways.",
            "The audit flags clips where the transcript does not match the audio length, which is exactly where Whisper hallucinates.",
            "Between the dictation scraps and the new session, we should have more than an hour of usable material.",
            "Once the voice works in Kokoro, the same recipe can be reused for any future voice with almost no extra work.",
            "The best part of the whole pipeline is that every step is reproducible from the runbook in the kit.",
        ],
    ),
    (
        "Dictation-style prose",
        [
            "Note to self: check the tire pressure before the road trip.",
            "Reminder that the warranty on the laptop expires in August.",
            "Idea for the blog post: compare the three open models on cost and quality.",
            "Follow up with the accountant about the quarterly estimates.",
            "Add a section on limitations to the report before submitting.",
            "Ask the building manager about parking for the moving van.",
            "Book the dentist for a cleaning sometime next month.",
            "Look up whether the flight includes a checked bag.",
            "Rewrite the opening paragraph so it states the result first.",
            "Try the new recipe with half the salt next time.",
        ],
    ),
    (
        "Technical vocabulary",
        [
            "The voicepack is a tensor of shape five ten by one by two fifty six.",
            "Misaki handles grapheme to phoneme conversion with an espeak fallback.",
            "The discriminator uses WavLM features for adversarial training.",
            "Kokoro runs an ISTFTNet decoder instead of a HiFi GAN.",
            "The monotonic alignment loss keeps the attention sharp.",
            "We upsample everything to twenty four kilohertz mono.",
            "The style encoder averages embeddings over two hundred samples.",
            "Fine-tuning starts from the pretrained eighty two million parameter checkpoint.",
            "The predictor learns duration, pitch, and energy jointly.",
            "TensorBoard shows the mel loss dropping from point eight to point two five.",
        ],
    ),
    (
        "Contrast and hedging",
        [
            "It is not that the model is bad; the data just was not ready.",
            "I would rather do this right once than do it twice.",
            "That said, the fallback plan is perfectly reasonable.",
            "On balance, the tradeoff favors the smaller model here.",
            "Maybe. Let me think about it overnight.",
            "I see the argument, but I am not convinced yet.",
            "In principle yes, in practice it depends on the mic.",
            "The results are good, though not quite human level.",
            "Frankly, the audit matters more than the training script.",
            "It works, as long as nobody touches the config.",
        ],
    ),
    (
        "Greetings and closers",
        [
            "Good morning! Here is what is on the agenda today.",
            "Thanks for the quick turnaround on the review.",
            "Talk to you later this afternoon.",
            "See you at the usual place at seven.",
            "Happy birthday! I hope the party goes well.",
            "Welcome back, how was the trip?",
            "Sorry I missed your call earlier.",
            "No worries, we can pick this up tomorrow.",
            "Have a great weekend, everyone.",
            "That is all for now, more soon.",
        ],
    ),
    (
        "Weather and small talk",
        [
            "It is supposed to clear up by the afternoon.",
            "The wind knocked over the recycling bins last night.",
            "I hear the farmers market is good this time of year.",
            "The days are getting noticeably longer already.",
            "We finally turned the heating off last week.",
            "There was hail, of all things, on Tuesday.",
            "The lake is warm enough to swim in now.",
            "Traffic was light because of the holiday.",
            "The cherry tree in the park is in full bloom.",
            "Bring a jacket; it gets cold after sunset.",
        ],
    ),
    (
        "Explanations",
        [
            "The reason it failed is simple: the file was never uploaded.",
            "Here is how it works, in three short steps.",
            "Think of the voicepack as a fingerprint of the speaking style.",
            "The audit exists because bad transcripts poison the whole run.",
            "A fine-tune adjusts the existing model rather than starting over.",
            "The model learned the pauses because the punctuation matched them.",
            "Each sentence teaches rhythm; only together do they teach a voice.",
            "The GPU is rented by the hour, so preparation saves money.",
            "Everything is scripted so the run can be repeated exactly.",
            "If a clip fails the checks, it is dropped, not fixed.",
        ],
    ),
    (
        "Mixed lengths",
        [
            "Yes.",
            "No, absolutely not.",
            "That depends.",
            "I will handle it first thing tomorrow morning.",
            "The short answer is that we do not know yet.",
            "Right, so the next step is the smoke test on the rented GPU.",
            "Fine.",
            "Let me put it this way: the data decides, not the model.",
            "One more pass through the checklist and we are done.",
            "Done and dusted.",
        ],
    ),
    (
        "Reading-flow paragraphs",
        [
            "There is a particular kind of quiet that settles over a house late at night, when the refrigerator hums and the floorboards cool.",
            "The instructions were clear enough, but the diagrams told a different story, and we followed the diagrams.",
            "Every few months someone reinvents the same workflow with newer tools and discovers the same tradeoffs.",
            "The recipe called for patience more than skill, which suited me fine on a slow Sunday.",
            "By the time the kettle whistled, the first page was already full of notes.",
            "He kept the receipt in a drawer with rubber bands, batteries, and keys to doors that no longer existed.",
            "The train slid past the harbor, where cranes stood like patient herons over the water.",
            "She argued the case so plainly that the objection simply ran out of room.",
            "Somewhere between the second and third coffee, the plan stopped being ambitious and started being possible.",
            "And that, in the end, was the whole trick: measure twice, cut once, and keep the offcuts.",
        ],
    ),
]


def render():
    """Return the session script as Markdown."""
    lines = [
        "# Voice recording session",
        "",
        "Record at 48 kHz, mono, WAV. Use a wired or USB mic, never Bluetooth. Keep the mic",
        "a hand-span from your mouth, slightly to the side. Quiet room, fans off.",
        "",
        "Before each part, record 10 seconds and run",
        "`python scripts/voice_blind_eval.py check <folder>`. Fix any problem it reports first.",
        "",
        "## Part 1: Enrollment (about 3 minutes, one file)",
        "",
        "Save as `enrollment/enrollment.wav`. This builds the new ZONOS voice profile.",
        "",
    ]
    lines += [f"{p}" + "\n" for p in ENROLLMENT]
    lines += [
        "## Part 2: Held-out test lines (one file per line)",
        "",
        "Save each line as `held-out/<name>.wav`. These never go into training. They are the",
        "real voice in the blind test. Say each line once, naturally.",
        "",
    ]
    lines += [f"- **{name}**: {text}" for name, text in HELD_OUT]
    total = sum(len(s) for _, s in BLOCKS)
    lines += [
        "",
        f"## Part 3: Training sentences (optional, {total} lines, about 35 minutes)",
        "",
        "Only needed for a later fine-tune. Save one file per block in `training/`, for",
        "example `training/01-everyday-statements.wav`. Pause one second between lines.",
        "If you stumble, pause two seconds and repeat the whole line.",
        "",
    ]
    n = 0
    for i, (title, sentences) in enumerate(BLOCKS, 1):
        lines += [f"### {i:02d}. {title}", ""]
        for s in sentences:
            n += 1
            lines.append(f"{n}. {s}")
        lines.append("")
    return "\n".join(lines)


def write_session(out):
    """Create the session folders, the script, and held-out/<name>.txt transcripts."""
    out = Path(out)
    for sub in ("enrollment", "held-out", "training"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "reading-script.md").write_text(render())
    for name, text in HELD_OUT:
        (out / "held-out" / f"{name}.txt").write_text(text + "\n")
    return out / "reading-script.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = write_session(parser.parse_args().out)
    print(f"Wrote {path}. Record into the enrollment, held-out and training folders there.")


if __name__ == "__main__":
    main()
