from constants import Constants
from player import Player
import numpy as np
from q_learner import QLearner
import matplotlib.pyplot as plt


class Game:
    def __init__(self, num_learning_rounds, learner=None, report_every=100):
        # Default to QLearner if not provided
        self.learner = learner if learner else QLearner()
        self.num_learning_rounds = num_learning_rounds
        self.report_every = report_every
        self.win = 0
        self.loss = 0
        self.game_count = 1
        self.win_rate_history = []  # List to store win rates over time

    def run(self):
        """Runs the blackjack game for a set number of rounds"""
        for _ in range(self.num_learning_rounds):
            deck, player, dealer, winner = self.reset_round()
            state = self.get_starting_state(player, dealer)

            while True:
                player_action = player.get_action(state)
                dealer_action = dealer.get_action(state)

                if player_action == Constants.hit:
                    player.hit(deck)

                if dealer_action == Constants.hit:
                    dealer.hit(deck)

                if self.is_bust(player):
                    winner = Constants.player2
                    break

                if self.is_bust(dealer):
                    winner = Constants.player1
                    break

                if player_action == Constants.stay and dealer_action == Constants.stay:
                    break

                # Update state and continue
                state = self.get_state(player, dealer)
                player.update(state, 0)

            # Finalize the game and update Q-values with the result
            if winner is None:
                winner = self.determine_winner(player, dealer)

            if winner == Constants.player1:
                self.win += 1
                player.update(self.get_final_state(
                    player, dealer), 1)  # Win reward
            else:
                self.loss += 1
                player.update(self.get_final_state(
                    player, dealer), -1)  # Loss penalty

            self.game_count += 1
            self.update_win_rate()
            self.report()

        # End of learning
        print("Learning finished!")
        self.learner._learning = False
        self.win = 0
        self.loss = 0

        # # Plot the win rate history after the game ends
        # self.plot_win_rate()

    def update_win_rate(self):
        """Calculates the current win rate and stores it in the win_rate_history list"""
        total_games = self.win + self.loss
        if total_games > 0:
            win_rate = self.win / total_games
            self.win_rate_history.append(win_rate)

    def report(self):
        if self.game_count % self.num_learning_rounds == 0:
            win_rate = self.win / (self.win + self.loss)
            print(f"Game {self.game_count}: Win rate = {win_rate}")
        elif self.game_count % self.report_every == 0:
            win_rate = self.win / (self.win + self.loss)
            print(f"Game {self.game_count}: Current win rate = {win_rate}")

    def get_state(self, player, dealer):
        """Return a tuple representing the state: player's hand value and dealer's showing value"""
        return (player.get_hand_value(), dealer.get_original_showing_value())

    def get_starting_state(self, player, dealer):
        """Initial state is the player's hand value and the dealer's visible card"""
        return (player.get_hand_value(), dealer.get_showing_value())

    def get_final_state(self, player, dealer):
        """Final state is the hand values of both players"""
        return (player.get_hand_value(), dealer.get_hand_value())

    def determine_winner(self, player, dealer):
        """Determine the winner based on hand values"""
        player_value = player.get_hand_value()
        dealer_value = dealer.get_hand_value()

        if player_value > dealer_value and player_value <= 21 or dealer_value > 21:
            return Constants.player1
        else:
            return Constants.player2

    def is_bust(self, player):
        """Check if a player has gone bust (hand value > 21)"""
        return player.get_hand_value() > 21

    def reset_round(self):
        """Reset the game state and deal cards to players"""
        deck = Deck()  # Assumes Deck is defined elsewhere
        player = self.learner
        dealer = Player()

        player.reset_hand()
        dealer.reset_hand()

        # Initial card deal
        player.hit(deck)
        dealer.hit(deck)
        player.hit(deck)
        dealer.hit(deck)

        return deck, player, dealer, None

    def plot_win_rate(self):
        """Plot the win rate history"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.win_rate_history, label="Win Rate")
        plt.xlabel("Games Played")
        plt.ylabel("Win Rate")
        plt.title("Win Rate Over Time")
        plt.legend()
        plt.show()


class Deck:
    def __init__(self):

        self.shuffle()

    def shuffle(self):
        cards = (np.arange(0, 10) + 1)
        cards = np.repeat(cards, 4*3)  # 4 suits x 3 decks
        np.random.shuffle(cards)
        self._cards = cards.tolist()

    def draw(self):
        return self._cards.pop()
