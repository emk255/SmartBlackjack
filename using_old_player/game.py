from constants import Constants
from player import Player
from dealer import Dealer
import random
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
        self.tie = 0
        self.game_count = 1
        self.win_rate_history = []  # List to store win rates over time
        self.reward_history = []
        self.reward = 0

    def run(self):
        """Runs the blackjack game for a set number of rounds"""
        for _ in range(self.num_learning_rounds):
            deck, player, dealer, winner = self.reset_round()
            state = self.get_state(player, dealer)

            # blackjack
            blackjack = False
            if player.get_hand_value() == 21:
                blackjack = True
                if dealer.get_hand_value() != 21:
                    winner = Constants.player1

            while not winner and not blackjack:
                player_action = player.get_action(state)
                if player_action == Constants.hit:
                    player.hit(deck)
                else:  # action is to stay
                    break

                if self.is_bust(player):
                    winner = Constants.player2
                    break

                # Update state and continue
                state = self.get_state(player, dealer)
                player.update(state, 0)

            while not winner and not blackjack:
                dealer_action = dealer.get_action()
                if dealer_action == Constants.hit:
                    dealer.hit(deck)
                else:  # action is to stay
                    break
                if self.is_bust(dealer):
                    winner = Constants.player1
                    break

            # Finalize the game and update Q-values with the result
            if winner is None:
                winner = self.determine_winner(player, dealer)
            reward = 0
            if winner == Constants.player1:
                self.win += 1
                reward = 1.5 if blackjack else 1
                player.update(self.get_final_state(
                    player, dealer), reward)  # Win 3:2 reward
                

            elif winner == Constants.player2:
                self.loss += 1
                player.update(self.get_final_state(
                    player, dealer), -1)  # Loss penalty
                reward = -1
                
            else:
                self.tie += 1
                player.update(self.get_final_state(
                    player, dealer), 0)
                reward = 0

            self.reward += reward
            self.reward_history.append(self.reward)

            self.game_count += 1
            self.update_win_rate()
            self.report()

        # End of learning
        print("Learning finished!")
        self.learner._learning = False
        # self.win = 0
        # self.loss = 0

        # # Plot the win rate history after the game ends
        # self.plot_win_rate()

    def update_win_rate(self):
        """Calculates the current win rate and stores it in the win_rate_history list"""
        total_games = self.win + self.loss
        if total_games > 0:
            win_rate = self.win / total_games
            self.win_rate_history.append(win_rate)
            # print(win_rate, total_games, self.win)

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

    # def get_starting_state(self, player, dealer):
    #     """Initial state is the player's hand value and the dealer's visible card"""
    #     return (player.get_hand_value(), dealer.get_showing_value())

    def get_final_state(self, player, dealer):
        """Final state is the hand values of both players"""
        return (player.get_hand_value(), dealer.get_hand_value())

    def determine_winner(self, player, dealer):
        """Determine the winner based on hand values"""
        player_value = player.get_hand_value()
        dealer_value = dealer.get_hand_value()

        if player_value > dealer_value:
            return Constants.player1
        elif player_value < dealer_value:
            return Constants.player2
        else:
            return None

    def is_bust(self, player):
        """Check if a player has gone bust (hand value > 21)"""
        return player.get_hand_value() > 21

    def reset_round(self):
        """Reset the game state and deal cards to players"""
        deck = Deck()
        player = self.learner
        dealer = Dealer()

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

    def plot_profit_loss(self):
        """Plot the reward history"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.reward_history, label="Profit/Loss")
        plt.xlabel("Games Played")
        plt.ylabel("Profit/Loss")
        plt.title("Profit/Loss Over Time")
        plt.legend()
        plt.show()

class Deck:
    def __init__(self):
        self._card_def = {
            '2H': 2, '3H': 3, '4H': 4, '5H': 5, '6H': 6, '7H': 7, '8H': 8, '9H': 9,
            '10H': 10, 'JH': 10, 'QH': 10, 'KH': 10, 'AH': 11,

            '2D': 2, '3D': 3, '4D': 4, '5D': 5, '6D': 6, '7D': 7, '8D': 8, '9D': 9,
            '10D': 10, 'JD': 10, 'QD': 10, 'KD': 10, 'AD': 11,

            '2C': 2, '3C': 3, '4C': 4, '5C': 5, '6C': 6, '7C': 7, '8C': 8, '9C': 9,
            '10C': 10, 'JC': 10, 'QC': 10, 'KC': 10, 'AC': 11,

            '2S': 2, '3S': 3, '4S': 4, '5S': 5, '6S': 6, '7S': 7, '8S': 8, '9S': 9,
            '10S': 10, 'JS': 10, 'QS': 10, 'KS': 10, 'AS': 11
        }

        self._cards = ['AH', 'AD', 'AC', 'AS', '2H', '2D', '2C', '2S', '3H',
                       '3D', '3C', '3S', '4H', '4D', '4C', '4S', '5H', '5D',
                       '5C', '5S', '6H', '6D', '6C', '6S', '7H', '7D', '7C',
                       '7S', '8H', '8D', '8C', '8S', '9H', '9D', '9C', '9S',
                       '10H', '10D', '10C', '10S', 'JH', 'JD', 'JC', 'JS', 'QH',
                       'QD', 'QC', 'QS', 'KH', 'KD', 'KC', 'KS']

    def draw(self):
        card = random.sample(self._cards, 1)[0]
        return (card, self._card_def[card])
