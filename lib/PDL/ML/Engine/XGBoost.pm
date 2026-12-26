package PDL::ML::Engine::XGBoost;

use strict;
use warnings;
use Exporter 'import';
use Carp qw(croak);
use XSLoader;

use PDL::Core;
use PDL::Types;
use PDL::Slices;

our $VERSION = '0.017';

our @EXPORT_OK = qw(
    dmatrix
    train
    load_model
    xgboost_version
);

XSLoader::load('PDL::ML::Engine::XGBoost', $VERSION);

sub dmatrix {
    my ($x, $y, %opts) = @_;
    croak 'dmatrix requires a 2D PDL ndarray' unless defined $x;
    my $missing = exists $opts{missing} ? $opts{missing} : 'NaN' + 0;
    my $xf = $x->float();
    my $dm = PDL::ML::Engine::XGBoost::DMatrix::_xs_from_pdl($xf, $missing);
    if (defined $y) {
        $dm->set_label($y->float());
    }
    return $dm;
}

sub train {
    my ($x, $y, %opts) = @_;
    my $rounds = delete $opts{num_boost_round} || 20;
    my $params = delete $opts{params}          || {};

    my $dm = (ref($x) && $x->isa('PDL::ML::Engine::XGBoost::DMatrix'))
        ? $x
        : dmatrix($x, $y);

    my $booster = PDL::ML::Engine::XGBoost::Booster::_xs_create($dm);
    for my $k (sort keys %{$params}) {
        $booster->set_param($k, '' . $params->{$k});
    }
    for my $i (0 .. $rounds - 1) {
        $booster->update($dm, $i);
    }
    return $booster;
}

sub load_model {
    my ($path) = @_;
    croak 'load_model requires a file path' unless defined $path && length $path;
    my $booster = PDL::ML::Engine::XGBoost::Booster::_xs_create(undef);
    $booster->load_model($path);
    return $booster;
}

sub engine_name     { return 'xgboost'; }
sub backend_version { return xgboost_version(); }

sub new {
    my ($class, %opts) = @_;
    my $rounds = defined $opts{num_boost_round} ? $opts{num_boost_round} : 20;
    my $params = ref($opts{params}) eq 'HASH' ? { %{ $opts{params} } } : {};
    return bless {
        num_boost_round => $rounds,
        params          => $params,
        (exists $opts{missing} ? (missing => $opts{missing}) : ()),
        _booster        => undef,
    }, $class;
}

sub fit {
    my ($self, $x, $y) = @_;
    croak 'fit($X, $y) requires feature matrix $X and target vector $y'
        unless defined $x && (defined $y || (ref($x) && $x->isa('PDL::ML::Engine::XGBoost::DMatrix')));
    my $dm = (ref($x) && $x->isa('PDL::ML::Engine::XGBoost::DMatrix'))
        ? $x
        : dmatrix($x, $y, (exists $self->{missing} ? (missing => $self->{missing}) : ()));
    $self->{_booster} = train(
        $dm, undef,
        num_boost_round => $self->{num_boost_round},
        params          => $self->{params},
    );
    return $self;
}

sub predict {
    my ($self, $x) = @_;
    croak 'Estimator has not been fitted' unless $self->{_booster};
    croak 'predict($X) requires a feature matrix $X or DMatrix' unless defined $x;
    my $dm = (ref($x) && $x->isa('PDL::ML::Engine::XGBoost::DMatrix'))
        ? $x
        : dmatrix($x, undef, (exists $self->{missing} ? (missing => $self->{missing}) : ()));
    return $self->{_booster}->predict($dm);
}

sub save {
    my ($self, $path) = @_;
    croak 'Cannot save unfitted estimator' unless $self->{_booster};
    croak 'save($path) requires a file path' unless defined $path && length $path;
    $self->{_booster}->save_model($path);
    return 1;
}

sub load {
    my ($class, $path) = @_;
    croak 'load($path) requires a file path' unless defined $path && length $path;
    my $booster = load_model($path);
    return bless {
        num_boost_round => 0,
        params          => {},
        _booster        => $booster,
    }, $class;
}

sub booster { return $_[0]->{_booster}; }

sub CLONE_SKIP { 1 }
sub PDL::ML::Engine::XGBoost::DMatrix::CLONE_SKIP { 1 }
sub PDL::ML::Engine::XGBoost::Booster::CLONE_SKIP { 1 }

1;

__END__

=encoding UTF-8

=head1 NAME

PDL::ML::Engine::XGBoost - XGBoost gradient boosting C API bindings for PDL

=head1 SYNOPSIS

    use PDL;
    use PDL::ML::Engine::XGBoost qw(dmatrix train load_model xgboost_version);

    my $X = float([[1, 2], [2, 3], [3, 4], [4, 5]]);
    my $y = float([3, 5, 7, 9]);

    my $booster = train(
        $X, $y,
        num_boost_round => 50,
        params          => {
            objective => 'reg:squarederror',
            max_depth => 3,
            eta       => 0.2,
        },
    );

    my $preds = $booster->predict(dmatrix($X));
    $booster->save_model('model.ubj');

=head1 DESCRIPTION

C<PDL::ML::Engine::XGBoost> binds L<PDL> ndarrays directly to XGBoost's pure-C API
(C<xgboost/c_api.h>) via C99 XS, enabling fast gradient-boosted decision tree
training, inference, and model persistence directly from Perl.

=head1 FUNCTIONS

Nothing is exported by default. Feature matrices have the dimensions (features,
samples), so each row of a printed matrix is one sample.

=head2 dmatrix

=for ref

Create a C<PDL::ML::Engine::XGBoost::DMatrix> from features and optional labels.

=for usage

    $dm = dmatrix($X);
    $dm = dmatrix($X, $y);
    $dm = dmatrix($X, $y, missing => -999);

C<$X> must have two dimensions, and C<$y> has one label for each sample. Both are
converted to C<float>. C<missing> is the value that stands for a missing feature,
NaN by default.

=head2 train

=for ref

Train a model and return it as a C<PDL::ML::Engine::XGBoost::Booster>.

=for usage

    $booster = train($X, $y, num_boost_round => 50, params => \%params);
    $booster = train($dm, undef, num_boost_round => 50, params => \%params);

Takes features and labels, or a DMatrix that has labels. C<num_boost_round> is the
number of rounds. It is 20 by default, and also if it is 0. C<params> is a hashref
of XGBoost parameters. Other options are ignored: to set C<missing>, make the
matrix with L</dmatrix>.

=head2 load_model

=for ref

Load a saved XGBoost model file into a C<PDL::ML::Engine::XGBoost::Booster>.

=for usage

    $booster = load_model($path);
    $booster->load_model($path);

The function returns a new booster. The method replaces the model in an existing
one, and returns nothing. Both die if the file cannot be loaded.

=head2 xgboost_version

=for ref

Return the linked C<libxgboost> version string (e.g. C<3.0.4>).

=for usage

    $ver = xgboost_version();

=head1 METHODS

There are three classes. C<PDL::ML::Engine::XGBoost> is a model with C<fit> and
C<predict>. A C<DMatrix>, from L</dmatrix>, holds samples. A C<Booster>, from
L</train> or L</load_model>, is a trained model.

=head2 new

=for ref

Create a model that is not fitted yet.

=for usage

    my $model = PDL::ML::Engine::XGBoost->new(
        num_boost_round => 50,
        params          => { objective => 'reg:squarederror', max_depth => 3 },
    );

C<num_boost_round> and C<params> are as for L</train>, and C<missing> is as for
L</dmatrix>.

=head2 fit

=for ref

Train the model on samples.

=for usage

    $model->fit($X, $y);
    $model->fit($dm);

Takes features and labels, or a DMatrix that has labels. Training starts again
from nothing each time. Returns the object.

=head2 predict

=for ref

Predict the values of samples.

=for usage

    my $predictions = $model->predict($X);
    my $predictions = $model->predict($dm);
    my $predictions = $booster->predict($dm);

A booster only takes a DMatrix. Returns a C<float> ndarray with one dimension. If
the objective gives several values for each sample, such as C<multi:softprob>, all
the values of the first sample come first. Dies if the model is not fitted.

=head2 save

=for ref

Write a fitted model to a file.

=for usage

    $model->save('model.ubj');

The file is as for L</save_model>. Returns 1. Dies if the model is not fitted.

=head2 load

=for ref

Read a model file into an object with C<fit> and C<predict>.

=for usage

    my $model = PDL::ML::Engine::XGBoost->load($path);

The options that were given to L</new> are not restored. If the object is fitted
again, it uses 20 rounds and the default parameters of XGBoost.

=head2 booster

=for ref

Return the C<Booster> of a model, or undef if it is not fitted.

=for usage

    my $booster = $model->booster;

=head2 engine_name

=for ref

Return the name of this engine, C<xgboost>.

=for usage

    my $name = PDL::ML::Engine::XGBoost->engine_name;

=head2 backend_version

=for ref

Return the version of XGBoost, as L</xgboost_version> does.

=for usage

    my $version = PDL::ML::Engine::XGBoost->backend_version;

=head2 set_label

=for ref

Set the labels of a DMatrix.

=for usage

    $dm->set_label($y->float);

Dies if the ndarray is not of type C<float>.

=head2 num_row

=for ref

Return the number of samples in a DMatrix.

=for usage

    my $samples = $dm->num_row;

=head2 num_col

=for ref

Return the number of features in a DMatrix.

=for usage

    my $features = $dm->num_col;

=head2 set_param

=for ref

Set one XGBoost parameter of a booster.

=for usage

    $booster->set_param('eta', 0.1);

=head2 update

=for ref

Train a booster for one more round.

=for usage

    $booster->update($dm, $round);

C<$dm> is a DMatrix with labels, and C<$round> is the number of the round, counted
from 0.

=head2 save_model

=for ref

Write a booster to a file.

=for usage

    $booster->save_model('model.ubj');

The extension chooses the format: C<.json> for JSON, and C<.ubj> for Universal
Binary JSON. Returns nothing. Dies if the file cannot be written.

=head1 TUTORIAL

This tutorial adapts the official XGBoost quickstart (constructing a
C<DMatrix>, training a gradient-boosted C<Booster>, predicting, and saving /
reloading the model) to Perl and L<PDL>.

=head2 1. Build a DMatrix from PDL ndarrays

Convert a 2D feature matrix C<$X> and 1D label vector C<$y> into an XGBoost
C<DMatrix> using C<dmatrix>:

    use strict;
    use warnings;
    use File::Temp qw(tempfile);
    use PDL;
    use PDL::ML::Engine::XGBoost qw(dmatrix train load_model xgboost_version);

    print 'XGBoost version: ', xgboost_version(), "\n";

    my $X = float([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
        [6, 7],
    ]);
    my $y = float([3, 5, 7, 9, 11, 13]);

    my $dm = dmatrix($X, $y);
    print 'DMatrix shape: ', $dm->num_row(), ' x ', $dm->num_col(), "\n";

=head2 2. Train a Booster and Predict

Pass either C<($dm, undef)> or raw C<($X, $y)> to C<train> along with
C<num_boost_round> and a C<params> hashref, then call C<predict> on a
C<DMatrix>:

    my $booster = train(
        $dm, undef,
        num_boost_round => 60,
        params          => {
            objective => 'reg:squarederror',
            max_depth => 3,
            eta       => 0.3,
        },
    );

    my $preds   = $booster->predict($dm);
    my $max_err = abs($preds - $y)->max();
    print 'Predictions:   ', $preds, "\n";
    print 'Max abs error: ', $max_err, "\n";

=head2 3. Save and Reload a Model

Persist the trained booster in Universal Binary JSON (C<.ubj>) or JSON format
with C<save_model> and reload it later with C<load_model>:

    my ($fh, $model_path) = tempfile('pdl_xgb_XXXXXX', SUFFIX => '.ubj', UNLINK => 1);
    close $fh;

    $booster->save_model($model_path);

    my $reloaded = load_model($model_path);
    my $preds2   = $reloaded->predict($dm);
    print 'Reload diff:   ', abs($preds - $preds2)->max(), "\n";

See F<examples/quickstart.pl> in the distribution for a complete runnable
script.

=head1 TYPES

Supports standard real numeric PDL types (C<byte>, C<short>, C<long>, C<longlong>, C<float>, C<double> as supported by the underlying library). Complex types (C<cfloat>, C<cdouble>) are not supported by this backend.


=head1 STABILITY NOTICE

This distribution is a Wave 2+ Layer 3b engine outside the Wave 1
L<PDL::ML> ndarray-runner contract. Its API is anticipated to evolve in
a future release to unify with L<PDL::ML>.

=head1 SEE ALSO

L<PDL>, L<PDL::Torch>, L<PDL::IO::Arrow>, L<PDL::IO::Protobuf>

=head1 AUTHOR

C.J. Collier <cjac@google.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Google LLC

This library is free software; you can redistribute it and/or modify it under
the same terms as Perl itself.

=cut
