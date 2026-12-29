"""Generate synthetic support tickets. All names, emails and phone numbers are invented."""
import argparse
import random

import pandas as pd

# Each inner list is one problem, worded in five different ways.
ISSUES = {
    "Billing": [
        ["I was charged twice for order {order}.", "There are two payments for the same order on my card.", "You took the money for order {order} two times.", "My bank statement shows a duplicate charge of {amount}.", "I paid once but was billed twice."],
        ["Please refund the {amount} you took last week.", "I am still waiting for my refund of {amount}.", "The refund for order {order} has not reached my bank.", "When will I get my money back for the {product} I returned?", "You promised a refund but nothing has been paid to my card."],
        ["I cancelled my subscription and you still took a payment.", "My plan was cancelled but I was charged again this month.", "Why am I billed for a subscription I ended?", "Stop charging my card, I cancelled last month.", "A payment of {amount} went out after I cancelled my plan."],
        ["The invoice total is wrong.", "My bill says {amount} but I agreed to a lower price.", "The amount on my invoice does not match what I paid.", "Can you correct the tax on my bill?", "I was charged more than the price shown for the {product}."],
        ["I need an invoice for order {order}.", "Please send me a receipt for my payment.", "Can I get a VAT invoice for the {product}?", "I can't find the receipt for the {amount} I paid.", "My company needs a copy of the bill for order {order}."],
        ["My card payment was declined.", "The payment failed but the money left my bank.", "My credit card is refused every time I try to pay.", "Payment for order {order} was rejected by the bank.", "I tried two cards and both payments failed."],
        ["The discount code did not reduce the price.", "I paid full price although I had a discount code.", "My voucher was accepted but I was charged the full amount.", "The promotion was not applied to my bill.", "You did not take the discount off my payment."],
        ["I don't recognise a charge of {amount} from you.", "What is this fee on my card statement?", "There is an extra charge on my bill that nobody explained.", "Why was I charged a fee of {amount}?", "I see an unknown payment to your company on my bank statement."],
    ],
    "Technical issue": [
        ["The app crashes when I open it.", "Your app closes by itself every few minutes.", "The mobile app keeps crashing on the settings page.", "Since the update the app crashes on my phone.", "I open the app and it shuts down straight away."],
        ["The website shows error 500.", "I get an error message on every page of your site.", "Your website is broken, the page goes white.", "The page will not load and shows an error.", "The site gives an unknown error when I search."],
        ["My {product} will not turn on.", "The {product} does not start any more.", "The {product} is dead even after charging it.", "Pressing the power button on my {product} does nothing.", "My {product} stopped working and will not switch on."],
        ["Bluetooth keeps disconnecting from my {product}.", "The {product} will not connect to my wifi.", "My {product} loses its connection every few minutes.", "I can't pair the {product} with my phone over bluetooth.", "The wifi connection on the {product} keeps dropping."],
        ["The screen freezes when I upload a photo.", "The app freezes and I have to restart my phone.", "My {product} screen is frozen and does not respond.", "Everything hangs when I press the button.", "The page freezes at checkout and the button does not work."],
        ["The software update failed.", "The update stops at 90 percent with an error.", "I can't install the new version of the app.", "My {product} has not worked properly since the last update.", "The download fails each time I try to update the {product}."],
        ["There is no sound from my {product}.", "The sound stopped working after the update.", "The audio on the {product} is broken.", "I hear only noise when I use the {product}.", "Videos in the app play without sound."],
        ["The battery on my {product} drains in an hour.", "The {product} battery does not charge any more.", "My {product} gets very hot and the battery dies.", "Charging the {product} does not work.", "The battery is empty after a few minutes of use."],
    ],
    "Account access": [
        ["I forgot my password.", "How do I reset my password?", "I need a new password because I can't remember mine.", "Please help me reset the password for my account.", "I have lost my password and can't log in."],
        ["The password reset email never arrives.", "I asked for a reset link but got no email.", "The password reset link says it has expired.", "The reset link in the email does not open.", "I requested a password reset three times and received nothing."],
        ["My account is locked.", "Please unlock my account.", "I was locked out after too many login attempts.", "It says my account is locked for security reasons.", "I typed the wrong password and now my account is blocked."],
        ["I can't log in even though my password is correct.", "The login page rejects my username and password.", "It says my login details are wrong but they are right.", "Signing in takes me back to the login page.", "I am not able to sign in to my account."],
        ["The verification code is not sent to my phone.", "I never receive the code I need to log in.", "The login code you text me is always rejected.", "I lost my phone and can't get the verification code.", "Two-factor authentication does not accept my code."],
        ["Someone else has logged in to my account.", "I think my account was hacked.", "I got a login alert that was not me, please secure my account.", "There is a sign in from another country on my account.", "Somebody changed the password on my account."],
        ["I need to change the email address I use to log in.", "How do I update the email on my account?", "I can't access the old email linked to my account.", "Please change the phone number for my account login.", "My account still uses my old email and I can't sign in."],
        ["My account was suspended and I don't know why.", "It says my account has been disabled.", "My username does not exist any more.", "My profile has disappeared and I can't sign in.", "Why was my account closed without notice?"],
    ],
    "Delivery": [
        ["My order {order} has not arrived.", "I am still waiting for my parcel.", "The delivery is {days} days late.", "Where is my order? It was due on Monday.", "The {product} I ordered has not been delivered yet."],
        ["The tracking page has not changed for {days} days.", "The tracking number does not work.", "Tracking says my parcel is still in the warehouse.", "I can't track order {order}, the number is not valid.", "There is no tracking update for my package."],
        ["The parcel arrived damaged.", "The box was crushed when the courier delivered it.", "My {product} was broken when the package arrived.", "The package was open and wet on arrival.", "The driver left my parcel in the rain and the box is damaged."],
        ["The courier says my order was delivered but I have nothing.", "Order {order} is marked as delivered but it is not here.", "My parcel was delivered to the wrong house.", "The driver delivered my package to someone else.", "Tracking says delivered but I never received the parcel."],
        ["I received the wrong item.", "You sent me a different product from the one I ordered.", "The parcel had someone else's {product} in it.", "I ordered a {product} and the package has something else.", "The wrong colour arrived in my delivery."],
        ["One item is missing from my parcel.", "Only half of order {order} was delivered.", "The package arrived without the {product}.", "Something is missing from the box I received.", "I ordered two items and only one arrived."],
        ["Can I change the delivery address for order {order}?", "I moved house, please send the parcel to my new address.", "The order is going to my old address.", "I typed the wrong delivery address.", "Please deliver order {order} to my office address."],
        ["The courier missed the delivery slot.", "Nobody came on the delivery day.", "The driver says I was not home but I was here all day.", "Can the courier deliver on another day?", "I waited all day and the driver never came with my parcel."],
    ],
    "General enquiry": [
        ["What are your opening hours?", "Are you open on Sunday?", "What time does the store close?", "Is your shop open during the holidays?", "When does the Kandy store open?"],
        ["Do you have a store in Colombo?", "Where is your nearest shop?", "Is there a store where I can see the {product}?", "Can I visit a shop to try the {product}?", "What is the address of your store?"],
        ["Do you have the {product} in other colours?", "Is the {product} available in black?", "Will the {product} be back in stock soon?", "Is the {product} still available?", "Do you have more of the {product} in stock?"],
        ["How long is the warranty on the {product}?", "Does the {product} come with a warranty?", "What does the warranty cover?", "Can I buy a longer warranty for the {product}?", "Is there a two year warranty on your products?"],
        ["Which {product} do you recommend for a beginner?", "What is the difference between the two {product} models?", "Which {product} is best for travel?", "Can you recommend a {product} for my daughter?", "Is the newer {product} model better?"],
        ["Do you offer a student discount?", "Do you have any offers on the {product}?", "When is your next sale?", "Is there a discount for buying more than one {product}?", "Do you have special offers for new customers?"],
        ["What is your returns policy?", "How many days do I have to return a {product}?", "Can I return a {product} if I don't like it?", "Do you accept returns in the store?", "Can I exchange the {product} for another model?"],
        ["Do you sell gift cards?", "Are you hiring at the moment?", "Can businesses place bulk orders with you?", "I would like to give feedback about your staff.", "Who can I speak to about working with your company?"],
    ],
}

# Short side remarks that make some tickets ambiguous. They are kept separate from ISSUES
# so that a sentence held out for testing never appears in training under another category.
SIDE_REMARKS = {
    "Billing": ["Also, the bill looked a bit high.", "I also have a small question about my last payment."],
    "Technical issue": ["Also, the app has been a bit slow.", "By the way, your website had an error yesterday."],
    "Account access": ["Also, logging in took me a few tries.", "By the way, I should update my password soon."],
    "Delivery": ["Also, the last parcel came a little late.", "By the way, the courier was hard to reach."],
    "General enquiry": ["Also, do you have any new products?", "By the way, are you open this weekend?"],
}

FIRST_NAMES = ["Nimal", "Ayesha", "Kasun", "Priya", "Tharindu", "Fathima", "Daniel", "Meera", "Ruwan", "Sofia"]
LAST_NAMES = ["Perera", "Silva", "Fernando", "Rajan", "Jayasuriya", "Nazeer", "Brown", "Kumar", "Bandara", "Lopez"]
PRODUCTS = ["headset", "smart watch", "tablet", "speaker", "keyboard", "camera"]
OPENINGS = ["Hi,", "Hello,", "Good morning,", "Dear support,", ""]
CLOSINGS = ["Please help.", "Thanks.", "This is urgent.", "Can someone look into this?", "I have contacted you before about this.", ""]


def fill(template, rng):
    return template.format(
        order=rng.randint(1000, 9999),
        amount=f"${rng.randint(5, 300)}.{rng.randint(0, 99):02d}",
        product=rng.choice(PRODUCTS),
        days=rng.randint(3, 14),
    )


def contact_details(rng):
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    email = f"{first}.{last}{rng.randint(1, 99)}@example.com".lower()
    phone = f"+1 202 555 01{rng.randint(0, 99):02d}"
    return rng.choice(
        [f"My name is {first} {last}.", f"You can reach me at {email}.", f"Call me on {phone}.", f"{first} {last}, {email}, {phone}"]
    )


def make_ticket(category, sentence, rng):
    parts = [rng.choice(OPENINGS), fill(sentence, rng)]
    if rng.random() < 0.25:
        other = rng.choice([c for c in ISSUES if c != category])
        parts.append(rng.choice(SIDE_REMARKS[other]))
    if rng.random() < 0.5:
        parts.append(contact_details(rng))
    parts.append(rng.choice(CLOSINGS))
    return " ".join(p for p in parts if p)


def generate(per_wording=6, seed=42):
    rng = random.Random(seed)
    rows = []
    for category, issues in ISSUES.items():
        for i, wordings in enumerate(issues):
            for j, sentence in enumerate(wordings):
                for _ in range(per_wording):
                    text = make_ticket(category, sentence, rng)
                    rows.append({"text": text, "category": category, "wording_id": f"{category}-{i}-{j}"})
    rng.shuffle(rows)
    tickets = pd.DataFrame(rows)
    tickets.insert(0, "ticket_id", [f"T{i:04d}" for i in range(1, len(tickets) + 1)])
    return tickets


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/tickets.csv")
    args = parser.parse_args()
    tickets = generate()
    tickets.to_csv(args.output, index=False)
    print(f"Wrote {len(tickets)} tickets to {args.output}")
