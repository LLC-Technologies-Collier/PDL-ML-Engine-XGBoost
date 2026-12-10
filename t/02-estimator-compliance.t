use strict;
use warnings;
use Test::More;
use Test::PDL::ML;
use PDL::LiteF;
use PDL::ML::Engine::XGBoost;

my $X_train = float([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7],
]);
my $y_train = float([3, 5, 7, 9, 11, 13]);

my $X_test = float([
    [2, 3],
    [5, 6],
]);

is_estimator_compliant(
    'PDL::ML::Engine::XGBoost',
    X        => $X_train,
    y        => $y_train,
    X_test   => $X_test,
    new_opts => {
        num_boost_round => 30,
        params          => {
            objective => 'reg:squarederror',
            max_depth => 3,
            eta       => 0.25,
        },
    },
    ext => '.ubj',
);

done_testing();
