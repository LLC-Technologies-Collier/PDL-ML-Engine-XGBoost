use 5.010;
use strict;
use warnings;
use ExtUtils::MakeMaker;
use Alien::XGBoost;
use PDL::Core::Dev;

my $cflags  = Alien::XGBoost->cflags // '';
my $libs    = Alien::XGBoost->libs   // '-lxgboost';
my $pdl_inc = PDL::Core::Dev::PDL_INCLUDE();

WriteMakefile(
    NAME               => 'PDL::ML::Engine::XGBoost',
    AUTHOR             => q{C.J. Collier <cjac@google.com>},
    VERSION_FROM       => 'lib/PDL/ML/Engine/XGBoost.pm',
    ABSTRACT_FROM      => 'lib/PDL/ML/Engine/XGBoost.pm',
    LICENSE            => 'perl_5',
    MIN_PERL_VERSION   => '5.010',
    CONFIGURE_REQUIRES => {
        'Alien::XGBoost'      => '0.011',
        'ExtUtils::MakeMaker' => '0',
        'PDL'                 => '2.080',
    },
    TEST_REQUIRES => { 'Test::More' => '0.88' },
    PREREQ_PM     => { 'PDL' => '2.080' },
    INC           => '-I. ' . $pdl_inc . ' ' . $cflags,
    XSMULTI       => 1,
    LIBS          => [ $libs ],
    clean         => { FILES => 'PDL-ML-Engine-XGBoost-* *.o XGBoost.bs XGBoost.c' },
    META_MERGE    => {
        'meta-spec' => { version => 2 },
        resources   => {
            repository => { type => 'git', url => 'https://github.com/PDLPorters/PDL-ML-Engine-XGBoost.git', web => 'https://github.com/PDLPorters/PDL-ML-Engine-XGBoost' },
            bugtracker => { web => 'https://github.com/PDLPorters/PDL-ML-Engine-XGBoost/issues' },
        },
    },
);
