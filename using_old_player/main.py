from game import Game
from q_learner import QLearner


def main():
    num_learning_rounds = 200
    # game = Game(num_learning_rounds, DQNLearner()) #Deep Q Network Learner
    game = Game(num_learning_rounds, QLearner())  # Q learner
    number_of_test_rounds = 100
    for k in range(0, number_of_test_rounds):
        game.run()
        # plot win rate for each round
    game.plot_win_rate()

    df = game.learner.get_optimal_strategy()
    print(df)
    df.to_csv('optimal_policy.csv')


if __name__ == "__main__":
    main()
