import random
"""
Represents a standard deck of playing cards in blackjack. Has attributes and methods that allows for storing values of cards as well as drawing cards at random without replacement. 

Attributes:
  _card_def (dict): A dictionary that maps card identifiers to respective values.
  _cards (list): A list containing all playing cards in blackjack. 
"""
class Deck:
    def __init__(self):
        """
        Initializes the deck by defining card values and creating list of cards.
        """
        ranks = [('Ace', 1), ('2', 2), ('3', 3), ('4', 4), ('5', 5), ('6', 6), ('7', 7), ('8', 8), ('9', 9), ('10', 10),
             ('Jack', 10), ('Queen', 10), ('King', 10)]
        suits = ['Spades', 'Diamonds', 'Hearts', 'Clubs']

        def __init__(self):
            self.cards = []
            for r in self.ranks:
                for s in self.suits:
                    c = Card()
                    c.rank = r[0]
                    c.value = r[1]
                    c.suit = s
                    self.cards.append(c)

    def draw(self):
        """
        Draws a card randomly from the deck without replacement.
        Returns: A tuple containing the card identifier and card value.
        """
        card = random.sample(self.cards, 1)[0]
        return card
